"""Compare the four full AliMeeting Far latency runs using the same 20 recordings."""
import hashlib
import json
from pathlib import Path

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
proofs = base/'evidence/inputs'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def count_speakers(path, session):
    rows = [line.split() for line in path.read_text().splitlines() if line.strip()]
    assert rows and all(r[0]=='SPEAKER' and r[1]==session for r in rows)
    return len({r[7] for r in rows})


def compare():
    manifest = root/'data/nemotron-eval/manifest.json'
    roster = {r['session']:r for r in read(manifest) if r['condition']=='ali-far'}
    assert len(roster)==20
    truth_counts = {}
    for uid, r in roster.items():
        assert sha(Path(r['file']))==r['sha256'] and sha(Path(r['ref']))==r['reference_sha256']
        truth_counts[uid] = count_speakers(Path(r['ref']),uid)
    release = read(base/'locks/hub.json')['nemotron']
    weight = root/'models/nemotron/Nemotron-3-Diarization.nemo'
    assert sha(weight)==release['files'][weight.name]['sha256']
    paper = read(proofs/'nemo-paper-table1.json')
    card = root/'models/nemotron/README.md'
    assert sha(card)==paper['model_card_sha256']
    section = card.read_text().split('#### AliMeeting Test Far\n',1)[1].split('\n####',1)[0]
    published = {}
    for line in section.splitlines():
        if line.startswith('| `Nemotron-3-Diarization`'):
            _, delay, der, sca, mae = [s.strip().replace('**','') for s in line.strip('|').split('|')]
            published[delay.split()[0]] = dict(DER_percent=float(der),SCA_percent=float(sca),speaker_count_MAE=float(mae))
    assert set(published)=={'30.4','1.04','0.64','0.32'}
    conditions = {}
    for delay, target in published.items():
        paper_der = paper['paper_targets'].get(delay,paper['additional_release_card_DER'])
        assert paper_der['AliMeeting Test Far']==target['DER_percent']
        pair_path = proofs/f'nemo-ali-far-{delay}-repeat-frames.json'
        pair = read(pair_path)
        assert pair['different_elements']==0 and pair['identical_rttms']==len(roster)
        frames = {r['uid']:r for r in pair['rows']}
        assert frames.keys()==roster.keys()
        observations = []
        for run, env, key in [('primary','nemotron','primary_tensor_sha256'),('repeat','nemotron-independent','repeat_tensor_sha256')]:
            folder = root/'outputs'/pair[run]
            cmd = read(folder/'command.json')
            assert cmd[0]==str(root/'env'/env/'bin/python') and 'model_path='+str(weight) in cmd
            assert 'collar=0' in cmd and 'ignore_overlap=false' in cmd
            score_proof = read(proofs/(folder.name+'-native-score.json'))
            assert score_proof['run']==folder.name and score_proof['recordings']==20
            assert sha(root/'logs'/(folder.name+'.log'))==score_proof['raw_inference_log_sha256']
            received = [json.loads(s) for s in (folder/'audio.jsonl').read_bytes().splitlines()]
            predicted = {}
            for row in received:
                audio = Path(row['audio_filepath'])
                uid = audio.stem
                assert uid not in predicted and audio.resolve()==Path(roster[uid]['file']).resolve()
                assert row['rttm_filepath']==roster[uid]['ref'] and row['offset']==0
                assert row['duration']==roster[uid]['frames']/16000 and 'uem_filepath' not in row
                hyp = folder/'rttm'/(uid+'.rttm')
                assert frames[uid]['rttm_sha256']==[sha(hyp)]*2
                assert frames[uid][key]==frames[uid]['primary_tensor_sha256']
                predicted[uid] = count_speakers(hyp,uid)
            assert predicted.keys()==roster.keys()
            observed = read(folder/'score.json')
            assert all(observed[k]==v for k,v in score_proof['native'].items())
            errors = [abs(n-truth_counts[uid]) for uid,n in predicted.items()]
            assert observed['SCA_percent']==100*errors.count(0)/20 and observed['speaker_count_MAE']==sum(errors)/20
            observations.append((observed,predicted))
        assert observations[0]==observations[1]
        observed,predicted = observations[0]
        conditions[delay] = dict(published=target,observed=observed,delta={k:observed[k]-v for k,v in target.items()},
                                 incorrect_speaker_counts={u:[truth_counts[u],n] for u,n in predicted.items() if truth_counts[u]!=n},
                                 frame_comparison_sha256=sha(pair_path),paired_posterior_elements=pair['all_elements'])
    result = dict(checkpoint_revision=release['revision'],checkpoint_sha256=sha(weight),recordings=20,
                  input_frames=sum(r['frames'] for r in roster.values()),manifest_sha256=sha(manifest),
                  conditions=conditions,reference_speaker_counts=truth_counts)
    (proofs/'nemo-ali-far-four-latencies.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    result = compare()
    for delay, row in result['conditions'].items():
        print(delay,row['observed'],row['incorrect_speaker_counts'])
