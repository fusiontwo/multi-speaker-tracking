"""Replay the published ASR postprocessors on the same two unmodified native prediction arrays."""
import argparse
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

import numpy as np
import pandas as pd
from jiwer import compute_measures
from lhotse import CutSet
from transformers import AutoProcessor

from dixtral_asr_runs import base, root, sha

repo=root/'src/dixtral'
sys.path[:0]=[str(repo),str(repo/'src')]
from txt_norm import get_text_norm
from utils import evaluation

prior='874450d02a3f35351755179f3da5e243694221a7'
release=json.loads((base/'locks/sources.json').read_bytes())['dixtral']['commit']
cohort=root/'outputs/dixtral-torch210-control'


def source(revision,name):
    return subprocess.check_output(['git','-C',str(repo),'show',revision+':'+name])


def compare(device):
    parent=cohort/('cpu210-trace' if device=='cpu' else 'cuda210')
    folder,=[p.parent for p in parent.glob('attempt-*/asr-raw-tokens.npz')]
    native,=folder.glob('decode/**/all_session_wer.csv')
    witness=cohort/'cpu210'/'attempt-001'
    original,=witness.glob('decode/**/all_session_wer.csv')
    minimum=cohort/'first-natural-batch.jsonl.gz'
    roster={cut.id:cut for cut in CutSet.from_file(minimum)}
    keys=json.loads((folder/'asr-token-keys.json').read_bytes())
    verified=json.loads((base/'evidence/inputs/dixtral-torch-version-cpu-pilot.json').read_bytes())
    config=json.loads((folder/'runtime.json').read_bytes())
    assert sha(minimum)==config['inputs']==verified['native_batch_sha256']
    assert config['device']==device and config['packages']['torch'].startswith('2.10.0')
    assert source(release,'src/utils/evaluation.py')==Path(evaluation.__file__).read_bytes()
    tokenizer=AutoProcessor.from_pretrained(root/'models/dixtral',local_files_only=True).tokenizer
    rows={}
    with np.load(folder/'asr-raw-tokens.npz',allow_pickle=False) as arrays, tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        historical=work/'checkpoint'
        archive=subprocess.check_output(['git','-C',str(repo),'archive',prior,'src','configs'])
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(historical,filter='data')
        stages={}
        for role,checkout in [('checkpoint',historical),('paper_release',repo)]:
            report=work/(role+'.json')
            subprocess.run([sys.executable,str(base/'recipes/dixtral_asr_reference_control.py'),str(checkout),
                str(root),str(minimum),str(folder/'asr-raw-tokens.npz'),str(report),role],check=True)
            stages[role]=json.loads(report.read_bytes())
        assert set(keys)==set(arrays)=={'0','1'}
        for idx,key in keys.items():
            cut=roster[key['cut']]
            uid=cut.recording.id
            assert sha(Path(cut.recording.sources[0].source))==verified['audio'][uid]
            ids=arrays[idx]
            raw=ids.copy()
            raw[raw==-100]=tokenizer.pad_token_id
            decoded=tokenizer.decode(raw,skip_special_tokens=True)
            new_segments=list(evaluation.process_session(ids.copy(),tokenizer,key['speaker'],cut))
            assert len(new_segments)==1
            evaluation.write_hypothesis_jsons(tmp,uid,pd.DataFrame(new_segments),get_text_norm('whisper_nsf'))
            rebuilt=Path(tmp)/'wer'/uid/'tcp_wer_hyp.json'
            expected=native.parent/'wer'/uid/'tcp_wer_hyp.json'
            assert sha(rebuilt)==sha(expected)
            if device=='cpu':
                assert sha(expected)==sha(original.parent/'wer'/uid/'tcp_wer_hyp.json')
            pattern=np.array([9909,1058,1262,34])
            prompt_starts=np.flatnonzero((np.lib.stride_tricks.sliding_window_view(raw,len(pattern))==pattern).all(1)).tolist()
            rows[uid]=dict(input_token_slots=len(ids),dtype=str(ids.dtype),pad_tokens=int((raw==tokenizer.pad_token_id).sum()),
                           prompt_sequence=pattern.tolist(),prompt_starts=prompt_starts,raw_text=decoded,
                           timestamp_tokens=evaluation.re.findall(r'<\|[\d.]+\|>',decoded),
                           released_segments=new_segments,
                           actual_hypothesis_sha256=sha(expected),independent_replay_sha256=sha(rebuilt))
    evidence=dict(device=device,source_commits=[prior,release],token_file_sha256=sha(folder/'asr-raw-tokens.npz'),
                  label_controls=stages,keys_sha256=sha(folder/'asr-token-keys.json'),source_blobs={c:{p:subprocess.check_output(
                      ['git','-C',str(repo),'rev-parse',c+':'+p],text=True).strip()
                      for p in paths} for c,paths in [(prior,('src/train_voxtral.py','src/voxtral/collator.py','src/voxtral/dataset.py',
                      'src/data/local_datasets.py','configs/train_voxtral/base.yaml')),(release,('src/utils/evaluation.py','src/data/postprocess.py',
                      'src/data/local_datasets.py','src/data/collators.py','src/train.py'))]},
                  raw_tracer_sha256=sha(base/'recipes/dixtral_trace_asr_tokens.py'),recordings=rows,
                  native_csv_sha256=sha(native),runtime_sha256=sha(folder/'runtime.json'),
                  tokenizer_sha256=sha(root/'models/dixtral/tekken.json'),
                  scope='Postprocessing comparison on two original recordings. Historical evaluator receives the same release-model output IDs.')
    path=base/'evidence/inputs'/f'dixtral-asr-postprocessing-{device}.json'
    if path.exists():
        assert json.loads(path.read_bytes())==evidence
    else:
        path.write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+'\n')
    historical_scores=stages['checkpoint']['historical_replay_on_release_tokens']
    strings=historical_scores['words']
    reducer=get_text_norm('whisper_nsf')
    labels=[reducer(r['label']) for r in strings]
    predictions=[reducer(r['prediction']) for r in strings]
    aligned=compute_measures(labels,predictions)
    for index,item in enumerate(keys.values()):
        uid=roster[item['cut']].recording.id
        hyp=native.parent/'wer'/uid/'tcp_wer_hyp.json'
        reference=native.parent/'wer'/uid/'ref.json'
        for observed,file in [(labels[index],reference),(predictions[index],hyp)]:
            segments=sorted(json.loads(file.read_bytes()),key=lambda s:s['start_time'])
            assert observed.split()==' '.join(s['words'] for s in segments).split()
    corrected={k:aligned[k] for k in ('wer','hits','substitutions','deletions','insertions')}
    assert corrected['hits']+corrected['substitutions']+corrected['deletions']==int(pd.read_csv(native)['cp_length'].sum())
    assert sum(corrected[k] for k in ('substitutions','deletions','insertions'))==int(pd.read_csv(native)['cp_errors'].sum())
    result=dict(raw_control_sha256=sha(path),published_table3_normalization='whisper_nsf',checkpoint_era_normalization='voxtral',
                before=historical_scores['errors'],after=corrected,
                scope='Same two real prediction streams and references. Changing only the text normalization recovers the native released reference and hypothesis for every word.')
    normalized=base/'evidence/inputs'/f'dixtral-asr-normalization-{device}.json'
    if normalized.exists():
        assert json.loads(normalized.read_bytes())==result
    else:
        normalized.write_text(json.dumps(result,indent=2)+'\n')
    print({k:v['generation_ids_changed_with_reference'] for k,v in stages.items()},
          {k:(v['prompt_starts'],len(v['timestamp_tokens'])) for k,v in rows.items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('device',choices=('cpu','cuda'))
    compare(parser.parse_args().device)
