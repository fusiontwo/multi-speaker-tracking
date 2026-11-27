"""Decode/scoring entry point for the SGLang and OpenMOSS benchmark distribution."""
import argparse
from dataclasses import asdict
import fcntl
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

parser=argparse.ArgumentParser()
parser.add_argument('dataset',choices=['movies','aishell','google','alimeeting'])
parser.add_argument('output',type=Path)
parser.add_argument('--start',type=int,default=0)
parser.add_argument('--count',type=int)
parser.add_argument('--score',action='store_true')
parser.add_argument('--list-pending',action='store_true',help='Print missing recording indices after validating existing outputs, without loading the model.')
parser.add_argument('--channel-mean',action='store_true',help='score original 8-channel AISHELL-4 mean waveforms from moss_aishell.sh')
parser.add_argument('--aishell-original',action='store_true',help='let the official reader average the eight original AISHELL-4 channels')
parser.add_argument('--movies-untimed',action='store_true',help='score the same Movies decodes against the publisher\'s untimed reference distribution')
parser.add_argument('--pilot-score',action='store_true',help='only validate the scorer on the first completed recording')
parser.add_argument('--score-prefix',type=int,help='score an exact incomplete prefix in published order and save its own diagnostic')
parser.add_argument('--device',default='auto')
parser.add_argument('--while-process',type=int,help='Yield between recordings when the compatible colocated process exits.')
args=parser.parse_args()
base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
if args.movies_untimed and not (args.dataset=='movies' and args.score):parser.error('--movies-untimed requires movies --score')
if args.dataset=='alimeeting':
    folder=root/'data/alimeeting/far_mean'
    metadata=folder.parent/'moss-far-mean.jsonl'
else:
    folder=root/'data'/('moss-movies-original' if args.movies_untimed else 'moss-'+args.dataset)/'validation'
    metadata=folder/'metadata.jsonl'
rows=[json.loads(s) for s in metadata.read_text().splitlines()]
expected={'movies':800,'aishell':20,'google':25,'alimeeting':20}[args.dataset]
assert len(rows)==len({r['file_name'] for r in rows})==expected
if args.dataset!='alimeeting':
    lock=json.loads((base/'locks'/('moss-movies-original.json' if args.movies_untimed else 'moss-'+args.dataset+'.json')).read_text())
    files={m['rfilename']:m for m in lock['files']}
args.output.mkdir(exist_ok=True,parents=True)
def target(row):
    return args.output/(Path(row['file_name']).stem+'.json')
if args.channel_mean and not (args.dataset=='aishell' and args.score):
    parser.error('--channel-mean requires aishell --score')
if args.aishell_original and (args.dataset!='aishell' or args.channel_mean):
    parser.error('--aishell-original requires AISHELL-4 and is incompatible with --channel-mean')
if args.aishell_original:
    audit=json.loads((base/'evidence/inputs/moss-aishell-eight-channel-reader.json').read_text())
    originals={r['published_mono']:r for r in audit['rows']}
    assert len(originals)==expected and originals.keys()=={Path(row['file_name']).name for row in rows}

def source(row):
    if args.aishell_original:
        r=originals[Path(row['file_name']).name]
        assert r['raw_reader_equals_arithmetic_mean'] and r['direct_flac_reader_f32le_sha256']==r['arithmetic_mean_f32le_sha256']
        return (root/'data/aishell4/test/wav'/(r['recording']+'.flac'),r['raw_sha256'],
                dict(frames=r['frames'],f32le_sha256=r['arithmetic_mean_f32le_sha256']))
    digest=row['sha256'] if args.dataset=='alimeeting' else files['validation/'+row['file_name']]['lfs']['sha256']
    return folder/row['file_name'],digest,None
if args.pilot_score and not args.score:
    parser.error('--pilot-score requires --score')
if args.list_pending and args.score:
    parser.error('--list-pending and --score are separate operations')
if args.score_prefix is not None and (not args.score or args.pilot_score or not 0 < args.score_prefix < expected):
    parser.error('--score-prefix needs --score and a positive count smaller than the full split')
if args.score:
    sys.path.insert(0,str(root/'src/sglang-eval'))
    from benchmarks.metrics.transcribe_diarize_metrics import DiarizationRow,compute_diarization_metrics
    from benchmarks.metrics.transcribe_diarize_metrics import clean_no_speaker,cp_cer_stats,_char_stats
    scored=[]
    evidence=[]
    if args.channel_mean:
        pairs=json.loads((base/'evidence/inputs/moss-benchmarks.json').read_text())['aishell']['pairs']
        names={r['published']:Path(r['raw']).stem for r in pairs}
        assert set(names)=={Path(r['file_name']).name for r in rows} and len(set(names.values()))==20
        sha_lines=(args.output/'preprocessing.sha256').read_text().splitlines()
        sha={Path(line.split(maxsplit=1)[1]).name:line.split()[0] for line in sha_lines}
    for row in rows[:args.score_prefix]:
        pred=target(row)
        audio,expected_sha,waveform=source(row)
        if args.pilot_score and not args.channel_mean and not pred.exists():continue
        if args.channel_mean:
            stem=names[Path(row['file_name']).name]
            pred=args.output/(stem+'.json')
            audio=args.output/(stem+'.wav')
            if args.pilot_score and not pred.exists():continue
            if audio.exists():
                with audio.open('rb') as fp:actual=hashlib.file_digest(fp,'sha256').hexdigest()
            else:
                actual=json.loads(audio.with_suffix('.wav.sha256.json').read_text())['original_sha256']
            assert actual==sha[audio.name]
        res=json.loads(pred.read_text())
        if args.channel_mean:
            assert res.get('input_sha256',actual)==actual
        else:
            with audio.open('rb') as stream:actual=hashlib.file_digest(stream,'sha256').hexdigest()
            assert actual==expected_sha==res['input_sha256'] and res['file_name']==row['file_name']
            if waveform:assert res['observed_waveform']==waveform
        if args.dataset=='movies':
            assert res['generation']['prompt']=='movies'
        scored.append(DiarizationRow(row['file_name'],str(audio),row['transcription'],res['raw_text']))
        evidence.append(dict(sample=row['file_name'],audio_sha256=actual,prediction_sha256=hashlib.sha256(pred.read_bytes()).hexdigest(),
                             prediction=pred.name,runtime=res.get('runtime'),generation=res.get('generation'),
                             **({'observed_waveform':res['observed_waveform']} if waveform else {})))
        if args.pilot_score:break
    assert len(scored)==(1 if args.pilot_score else args.score_prefix or expected)
    m=compute_diarization_metrics(scored)
    suffix = f'-first-{args.score_prefix}' if args.score_prefix else '-pilot' if args.pilot_score else ''
    dest=args.output/('score'+('-untimed' if args.movies_untimed else '')+suffix+'.json')
    from moss_text_scoring import appendix_text, normalized_release_score
    stats=[]
    for row in scored:
        ref,pred=map(appendix_text,(row.reference_text,row.prediction_text))
        cer=_char_stats(clean_no_speaker(ref),clean_no_speaker(pred))
        cp=cp_cer_stats(ref,pred)
        stats.append(dict(sample=row.sample_id,cer_errors=cer.errors,cer_chars=cer.ref_chars,cp_errors=cp.errors,cp_chars=cp.ref_chars,cp_valid=cp.valid))
    def percent(numerator,denominator):
        den=sum(s[denominator] for s in stats)
        return 100*sum(s[numerator] for s in stats)/den if den else None
    cer,cp=percent('cer_errors','cer_chars'),percent('cp_errors','cp_chars')
    payload=dict(asdict(m),appendix_release_reducer=normalized_release_score(scored),metadata_sha256=hashlib.sha256(metadata.read_bytes()).hexdigest(),inputs=evidence,
                 appendix=dict(cer_no_spk=cer,cp_cer=cp,delta_cer=cp-cer if cp is not None and cer is not None else None,
                               samples=stats))
    if args.score_prefix:
        payload['coverage']=dict(scope='ordered prefix',completed=len(scored),full=expected)
    with NamedTemporaryFile(mode='w',dir=dest.parent,prefix=dest.name+'.',suffix='.pending',delete=False) as stream:
        temporary=Path(stream.name)
        json.dump(payload,stream,indent=2)
        stream.write('\n')
    temporary.chmod(0o644)
    temporary.replace(dest)
    print(m.metrics_percent)
else:
    decoder=None
    max_tokens=5120 if args.dataset=='movies' else 65536
    prompt='movies' if args.dataset=='movies' else 'timestamps'
    prompt_text=json.loads((base/'locks/moss-paper-prompts.json').read_text())['prompts'][prompt]
    prompt_hash=hashlib.sha256(prompt_text.encode()).hexdigest()
    revision=json.loads((base/'locks/hub.json').read_text())['moss']['revision']
    @lru_cache(maxsize=1)
    def archived_predictions(folder):
        if folder.parent!=root/'outputs':
            return {}
        prefix=f'outputs/{folder.name}/'
        index=base/'evidence/execution-members.json'
        return {r['member'][len(prefix):]:r['raw_sha256'] for r in json.loads(index.read_bytes())
                if r['member'].startswith(prefix)}

    def verify_record(row, dest, sha, waveform):
        raw=dest.read_bytes()
        receipt=dest.with_suffix('.prediction.sha256')
        known=receipt.read_text().strip() if receipt.is_file() else archived_predictions(dest.parent.resolve()).get(dest.name)
        if known is not None:
            assert hashlib.sha256(raw).hexdigest()==known, f'Prediction checksum mismatch: {dest}'
        old=json.loads(raw)
        generation=old['generation']
        assert isinstance(old['raw_text'],str) and isinstance(old['segments'],list)
        assert old['file_name']==row['file_name'] and old['input_sha256']==sha
        assert old['runtime']['python']==sys.executable and old['runtime']['checkpoint']==revision
        assert generation['prompt']==prompt and generation['prompt_sha256']==prompt_hash
        assert generation['max_new_tokens']==max_tokens and generation['do_sample'] is False
        if waveform:assert old['observed_waveform']==waveform

    pending=[]
    for index,row in enumerate(rows[args.start:(args.start+args.count if args.count else None)],args.start):
        dest=target(row)
        if args.list_pending and not dest.exists():
            pending.append(index)
            continue
        p,expected_sha,waveform=source(row)
        with p.open('rb') as stream:sha=hashlib.file_digest(stream,'sha256').hexdigest()
        assert sha==expected_sha
        if args.list_pending:
            verify_record(row,dest,sha,waveform)
            continue
        with dest.with_suffix('.decode.lock').open('a') as guard:
            fcntl.flock(guard,fcntl.LOCK_EX)
            if dest.exists():
                verify_record(row,dest,sha,waveform)
                continue
            if args.while_process and not Path(f'/proc/{args.while_process}').is_dir():
                print('Colocated process finished. Verified recordings have been saved.',flush=True)
                break
            if decoder is None:
                from moss import ReleaseDecoder
                decoder=ReleaseDecoder(args.device)
            result=decoder.transcribe(p,max_tokens,prompt,expected_waveform=waveform,
                                      trace_terminal_logits=args.dataset=='google')
            assert result['input_sha256']==sha
            result.update(file_name=row['file_name'])
            temporary=dest.with_suffix('.json.pending')
            payload=json.dumps(result,ensure_ascii=False).encode()
            with temporary.open('wb') as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            checksum=dest.with_suffix('.prediction.sha256')
            checksum_part=checksum.with_suffix('.sha256.pending')
            with checksum_part.open('w') as stream:
                stream.write(hashlib.sha256(payload).hexdigest()+'\n')
                stream.flush()
                os.fsync(stream.fileno())
            directory=os.open(dest.parent,os.O_RDONLY|os.O_DIRECTORY)
            try:
                checksum_part.replace(checksum)
                os.fsync(directory)
                temporary.replace(dest)
                os.fsync(directory)
            finally:
                os.close(directory)
            print(p.name,flush=True)
    if args.list_pending:
        print(*pending)
