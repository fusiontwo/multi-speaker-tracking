"""Held-out raw reference-channel ASR with development-only decoder selection."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

from evaluation.io import digest, write_jsonl
from evaluation.libricss_original_asr import original_inputs, decode, word_error


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--development', default='results/metrics/libricss_original_asr_dev/summary.json')
    p.add_argument('--output', default='results/metrics/libricss_original_asr_test')
    p.add_argument('--work', default='/dev/shm/multispeaker_libricss_test_asr')
    p.add_argument('--assets', default='/dev/shm/multispeaker_libricss_asr/AM')
    a = p.parse_args()
    dev = json.loads(Path(a.development).read_text())
    if dev['split'] != 'dev' or not dev['complete_session0'] or dev['utterances'] != 544:
        raise ValueError('Actual complete dev-only selection required')
    setting = dev['corrected_dev_min']
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    # Persist selection before loading any held-out references or running ASR.
    protocol = dict(created_utc=datetime.now(timezone.utc).isoformat(),
        selection_policy='corrected_dev_min', selection={k:setting[k] for k in ['lmwt','word_insertion_penalty']},
        dev_summary_sha256=digest(a.development), split='test', seed=2026, channel=0,
        source_hashes={str(p):digest(p) for p in [Path(__file__),Path('evaluation/libricss_original_asr.py')]},
        task='Original oracle-utterance raw-channel ASR; not separation/diarization recovery',
        test_selection=False, original_paper_reproduction=False)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    rows = original_inputs('test')
    if len(rows) != 4479:
        raise ValueError('All original held-out utterances required')
    inputs = [dict(r,decode_id=r['utterance_id'],channel=0) for r in rows]
    write_jsonl(out/'inputs.jsonl',inputs)
    hypotheses, provenance = decode(inputs,a.assets,a.work,device='cpu')
    # All decoder outputs are retained for audit; only the frozen setting is scored.
    shutil.copy2(Path(a.work)/'hypotheses.jsonl',out/'all_decoder_outputs.jsonl')
    shutil.copy2(Path(a.work)/'batches.jsonl',out/'batches.jsonl')
    chosen = next(h for h in hypotheses if all(h[k] == v for k,v in protocol['selection'].items()))
    records = []
    for row in rows:
        hypothesis = chosen['hypotheses'][row['utterance_id']]
        records.append(dict(utterance_id=row['utterance_id'],manifest_utterance_id=row['manifest_utterance_id'],
            session=row['session'],split='test',reference=row['reference'],hypothesis=hypothesis,
            word_errors=word_error(row['reference'],hypothesis),reference_words=len(row['reference']),
            waveform_seconds=row['frames']/16000,source_sha256=row['audio_sha256']))
    write_jsonl(out/'predictions.jsonl',records)
    errors=sum(r['word_errors'] for r in records);words=sum(r['reference_words'] for r in records)
    result=dict(status='completed_held_out_original_raw_ASR',recordings=len({r['session'] for r in records}),
        utterances=len(records),word_errors=errors,reference_words=words,WER=errors/words,
        protocol_sha256=digest(out/'protocol.json'),predictions_sha256=digest(out/'predictions.jsonl'),
        asr_provenance=provenance,volatile_lattice_cache=a.work,
        limitation='Original AM/LM; oracle release utterance boundaries. Modern binding/runtime and seeded ordering differ; no target baseline or recovered-utterance claim.')
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['status','utterances','WER']}),flush=True)


if __name__ == '__main__':
    main()
