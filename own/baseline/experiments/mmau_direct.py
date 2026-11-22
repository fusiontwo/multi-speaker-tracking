"""MMAU public test-mini DIRECT using the same frozen original-Qwen runner.

The 9,000 answer-withheld test items are a different partition. No submission
is made to an external evaluation service. No MMAR outcomes tune this run.
"""
import argparse
import json
from pathlib import Path
import time
from evaluation.io import read_jsonl,write_jsonl,digest
from experiments import mmar_direct as runner

ROOT=Path('results/metrics/mmau_direct_full')


def prepare():
    if (ROOT/'protocol.json').exists():raise ValueError('MMAU protocol already frozen')
    manifest=read_jsonl('data_external/mmau/audio_manifest.jsonl')
    metadata=read_jsonl('data_external/mmau/metadata.jsonl')
    rows=runner.inference_rows(metadata,manifest)
    if len(rows)!=1000:raise ValueError('Incomplete test-mini partition')
    write_jsonl(ROOT/'inference_plan.jsonl',rows)
    shared=json.loads(Path('results/metrics/mmar_direct_full/protocol.json').read_text())
    protocol={key:shared[key] for key in ['seed','model_path','model_file_hashes','prompt_path','prompts_sha256',
        'prompt_provenance','backend_sha256','code_sha256','max_new_tokens','do_sample','invalid_answer_policy',
        'cpu_memory','gpu_memory','audio_policy','long_audio_policy']}
    protocol.update(status='Original Qwen DIRECT on all public MMAU test-mini questions; not full RAISE or the hidden-answer 9000 test',
        sample_count=1000,prepared_timestamp_ns=time.time_ns(),plan_sha256=digest(ROOT/'inference_plan.jsonl'),
        metadata_sha256=digest('data_external/mmau/metadata.jsonl'),
        audio_manifest_sha256=digest('data_external/mmau/audio_manifest.jsonl'),
        archive_provenance_sha256=digest('data_external/mmau/provenance.json'),
        wrapper_sha256=digest(__file__),long_audio_count=sum(r['duration_seconds']>30 for r in rows),
        previously_exposed_debug_id=None,
        split_note='All author public test-mini annotations, pinned Git/HF versions cross-checked exactly. No tuning on these outputs. Original RAISE does not state the MMAU partition/version.')
    runner.atomic_json(ROOT/'protocol.json',protocol)
    print(json.dumps(dict(prepared=len(rows),long_clips=protocol['long_audio_count'],protocol_sha256=digest(ROOT/'protocol.json'))),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','run']);a=parser.parse_args()
    if a.stage=='prepare':prepare()
    else:
        protocol=json.loads((ROOT/'protocol.json').read_text())
        if protocol['wrapper_sha256']!=digest(__file__):raise ValueError('Frozen wrapper changed')
        runner.ROOT=ROOT
        runner.run()


if __name__=='__main__':main()
