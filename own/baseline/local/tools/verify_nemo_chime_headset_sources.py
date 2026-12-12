"""Run the CHiME organizer's device converter and IHM reader on the NOTSOFAR evaluation lapels."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

base = Path(__file__).resolve().parents[1]
assets = (base / '.artifacts').resolve()
inputs = base / 'evidence/inputs'
source = assets / 'src/chime-utils'
sys.path.insert(0, str(source))
from chime_utils.dgen.notsofar1 import convert2chime
from chime_utils.dgen.utils import get_mappings
from chime_utils.dprep.lhotse import get_sess_audio
from chime_utils.text_norm import get_txt_norm


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def main(pilot):
    challenge = read(inputs / 'diarizen-nsf-challenge-eval.json')
    mapping = get_mappings('chime8')
    normalize = get_txt_norm('chime8')
    revision = challenge['challenge_commit']
    scripts = {}
    for name in ('dgen/notsofar1.py', 'dgen/c8map.json', 'dgen/utils.py', 'dprep/lhotse.py'):
        name = 'chime_utils/' + name
        original = subprocess.check_output(['git', '-C', source, 'show', revision + ':' + name])
        assert original == (source / name).read_bytes()
        scripts[name] = hashlib.sha256(original).hexdigest()
    assert scripts['chime_utils/dgen/c8map.json'] == challenge['mappings_sha256']
    meta_lock = read(base / 'locks/nsf-headset-metadata.json')
    close = read(base / 'locks/nsf-close.json')
    assert close['sha'] == meta_lock['revision'] == challenge['microsoft_revision']
    files = {r['rfilename']: r for r in close['files']}
    roster = {r['challenge_id']: r for r in challenge['rows']}
    pcm = read(inputs / 'nemo-nsf-headset-pcm.json')
    local = {m['session']: m for m in read(assets / 'data/nemotron-eval/mhm.json')}
    rows = {}
    subset = pcm['rows'][:1] if pilot else pcm['rows']
    for meeting in subset:
        meeting_id = meeting['meeting']
        rel = Path('benchmark-datasets/eval_set/240629.1_eval_small_with_GT/MTG') / meeting_id
        raw = assets / 'data/nsf-audio' / rel
        lapels = assets / 'data/nsf-close' / rel / 'close_talk'
        metadata = read(raw / 'gt_meeting_metadata.json')
        participants = {mapping['spk_map']['notsofar1'][p]: lapel
                        for p, lapel in metadata['ParticipantAliasToCtDevice'].items()}
        sources = {}
        for speaker, lapel in participants.items():
            wave = lapels / (lapel + '.wav')
            actual = sha(wave)
            assert actual == meeting['inputs_sha256'][lapel] == files[str(rel/'close_talk'/wave.name)]['lfs']['sha256']
            sources[speaker] = actual
        assert set(participants.values()) == set(meeting['inputs_sha256'])
        sessions = {}
        with TemporaryDirectory(dir=assets/'staging') as tmp:
            via = Path(tmp) / meeting_id
            via.mkdir()
            for name in ('gt_meeting_metadata.json','gt_transcription.json','devices.json'):
                payload = (raw / name).read_bytes()
                if name != 'gt_transcription.json':
                    oid = hashlib.sha1(f'blob {len(payload)}\0'.encode() + payload).hexdigest()
                    assert oid == meta_lock['files'][str(rel/name)]
                (via/name).symlink_to(raw/name)
            (via/'close_talk').symlink_to(lapels, target_is_directory=True)
            for session in meeting['sessions']:
                challenge_row = roster[session]
                prefix, device = challenge_row['uid'].split('_sc_')
                assert prefix == meeting_id and mapping['sessions_map']['notsofar1'][f'{prefix}_{device}_sc'] == session
                assert sha(raw/'gt_transcription.json') == challenge_row['source_json_sha256']
                far = via / ('sc_' + device)
                far.symlink_to(raw/far.name, target_is_directory=True)
                assert sha(far/'ch0.wav') == challenge_row['audio_sha256']
                out = Path(tmp) / ('generated-' + session)
                convert2chime('eval', str(far), session, mapping['spk_map']['notsofar1'], normalize, str(out), is_sc=True)
                records = get_sess_audio(str(out), 'notsofar1', 'eval', session, 'ihm')
                resolved = {}
                for record in records:
                    spk = record.id.removeprefix(session + '-')
                    single, = record.sources
                    assert single.type == 'file' and single.channels == [0]
                    assert Path(single.source).samefile(lapels/(participants[spk]+'.wav'))
                    assert record.sampling_rate == 16000 and record.num_samples == meeting['frames']
                    assert spk not in resolved
                    resolved[spk] = sources[spk]
                ref = Path(local[session]['ref'])
                assert sha(ref) == local[session]['reference_sha256']
                forced = {line.split()[7].removeprefix('notsofar1_') for line in ref.read_text().splitlines() if line}
                assert forced == set(resolved) == set(participants)
                assert set(local[session]['headsets']) == set(participants.values())
                sessions[session] = dict(device_manifest_sha256=sha(out/'devices/eval'/(session+'.json')),
                                         forced_sha256=sha(ref), ihm_sources=resolved)
        a, b = sessions.values()
        assert a['ihm_sources'] == b['ihm_sources']
        rows[meeting_id] = dict(frames=meeting['frames'], sources=participants, sessions=sessions)
    condition_count = sum(len(v['sessions']) for v in rows.values())
    distinct_inputs = sum(len(v['sources']) for v in rows.values())
    if not pilot:
        assert (len(rows), condition_count, distinct_inputs) == (80, 160, 379)
    report=dict(challenge_commit=revision, challenge_sources_sha256=scripts, microsoft_revision=close['sha'],
                original_close_talk_manifest_sha256=sha(base/'locks/nsf-close.json'),
                prior_pcm_sha256=sha(inputs/'nemo-nsf-headset-pcm.json'), meetings=len(rows), sessions=condition_count,
                unique_lapels=distinct_inputs, speaker_distribution=dict(Counter(len(v['sources']) for v in rows.values())),
                rows=rows, scope='Direct invocation of the organizer converter on the 160 SC session IDs followed by its IHM reader. It exposes individual lapel sources. The organizer top-level evaluation command enumerates MC sessions. This does not supply an NVIDIA mixed waveform or establish its mixing, session weighting or batch order.')
    target = inputs / ('nemo-nsf-chime-headset-'+('pilot' if pilot else 'full')+'.json')
    if target.exists():
        assert read(target) == json.loads(json.dumps(report))
    else:
        target.write_text(json.dumps(report,indent=2)+'\n')
    print(len(rows),condition_count,distinct_inputs,flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',action='store_true')
    main(parser.parse_args().pilot)
