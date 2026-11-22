"""Paired four-stream and reference-microphone tcpWER with the organizer normalization."""
import argparse
import json
import tempfile
from functools import partial
from pathlib import Path

import meeteval
import pandas as pd
import soundfile as sf
from baselines.mca_dcf_ds.infer_four_stream import require_acceptance

from evaluation.io import digest, read_jsonl, write_jsonl
from experiments.notsofar_adapted_separation import native_asr
from experiments.notsofar_original_word_scorer import assign_words
from scripts.serial_experiments import save
from utils.scoring import df_to_seglst, get_txt_norm, normalize_segment


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--inference-root',type=Path,required=True)
    parser.add_argument('--acceptance',type=Path,required=True)
    args=parser.parse_args()
    root=args.inference_root
    if (root/'word_scores.json').exists():
        raise FileExistsError('Completed scoring receipt is preserved')
    require_acceptance(args.acceptance,root.parent/'selected.pt')
    run = json.loads((root / 'complete.json').read_text())
    cfg = json.loads((root / 'protocol.json').read_text())
    if (run.get('diagnostic',True) or run.get('acceptance_sha256')!=digest(args.acceptance)
            or run['protocol_sha256']!=digest(root/'protocol.json') or cfg['model']!=digest(root.parent/'selected.pt')):
        raise ValueError('Inference is not qualified for ASR')
    sid, device = cfg['session'], cfg['recording']
    tag = sid + '_' + device
    paths = [Path(r['file']) for r in run['streams']]
    speakers = [r['speaker'] for r in run['streams']]
    hashes = [digest(p) for p in paths]
    if hashes != [r['sha256'] for r in run['streams']]:
        raise ValueError('Changed waveform')
    import hashlib
    pcm=[hashlib.sha256(sf.read(p,dtype='float32')[0].tobytes()).hexdigest() for p in paths]
    if len(set(pcm))!=len(pcm):
        raise ValueError('Identical PCM streams cannot be scored as a repaired model')
    receipts = [root / f'recognized_{i}.json' for i in range(len(paths))]
    if not all(p.is_file() for p in receipts):
        native_asr(paths, speakers, root, tag, cfg)
    streams = [json.loads(p.read_text()) for p in receipts]
    for stream, waveform, speaker in zip(streams, hashes, speakers, strict=True):
        if (stream['wav_sha256'] != waveform or stream['source_sha256'] != digest('experiments/notsofar_adapted_separation.py')
                or any(w['speaker'] != speaker for w in stream['words'])):
            raise ValueError('ASR receipt does not match the waveform or speaker')
    items = [w for stream in streams for w in stream['words']]
    write_jsonl(root / 'words.jsonl', items)
    raw_path=Path('results/metrics/notsofar_native_whisper/test') / sid / device / 'ctm.jsonl'
    control=json.loads((raw_path.parent/'complete.json').read_text())
    if control['word_sha256']!=digest(raw_path) or control['input_sha256']!=cfg['inputs'][0]:
        raise ValueError('Original raw recognition data changed')
    raw = read_jsonl(raw_path)
    physical = [dict(words=r['word'], start_time=r['start'], end_time=r['end'], speaker='mix', session_id=tag) for r in raw]
    assigned = assign_words(physical, json.loads((root / 'activity.json').read_text()))
    separated = [dict(words=r['word'], start_time=r['start'], end_time=r['end'], speaker=r['speaker'], session_id=tag) for r in items]
    sess = next(s for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset']=='notsofar' and s['session']==sid)
    truth = pd.DataFrame(json.loads(Path(sess['utterances'][0]['annotation_source']).read_text()))
    truth['session_id'] = tag
    normalize = partial(normalize_segment, tn=get_txt_norm('chime8'))
    reference = df_to_seglst(truth).map(normalize)
    scores = {}
    with tempfile.TemporaryDirectory(dir=root) as temp:
        for name, words in [('raw', assigned), ('separated', separated)]:
            fp = Path(temp) / (name + '.json')
            fp.write_text(json.dumps(words or [dict(words='', speaker='empty', start_time=0., end_time=0., session_id=tag)]))
            hyp = meeteval.io.load(fp).map(normalize)
            value = meeteval.wer.tcpwer(reference=reference, hypothesis=hyp, collar=5)[tag]
            cp=meeteval.wer.cpwer(reference=reference,hypothesis=hyp)[tag]
            scores[name] = dict(cpWER=cp.error_rate,cp_errors=cp.errors,tcp_errors=value.errors, reference_words=value.length, tcpWER=value.error_rate,
                                insertions=value.insertions, deletions=value.deletions, substitutions=value.substitutions)
    save(root / 'word_scores.json', dict(scores=scores, stream_asr_s=[s['seconds'] for s in streams], unique_waveforms=len(set(pcm)), acceptance=digest(args.acceptance),raw_transcript=digest(raw_path),
         raw_input=digest(raw_path.parent/'complete.json'),
         weights=cfg['model'], protocol=digest(root/'protocol.json'), input_receipt=digest(root/'complete.json'),
         transcript=digest(root/'words.jsonl'), scorer_source=digest(__file__), organizer=digest('vendor/notsofar_challenge/utils/scoring.py'),
         scope='Previously examined real meeting. Identical organizer Large-v3 and CHiME8 normalization on all streams and the same raw microphone. Five-second collar for tcpWER. Raw word attribution uses this run’s NSD. cpWER is the speaker-permutation WER without time constraints.'))


if __name__=='__main__':
    main()
