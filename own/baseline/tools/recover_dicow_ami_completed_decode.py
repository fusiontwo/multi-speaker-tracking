"""Recover the finished 14-recording raw decode after its outer shell read a changed script."""
import ast
import csv
import fcntl
import hashlib
import json
from pathlib import Path
import re
import subprocess

from dicow_runs import base, cuts, reference_path, root, verify_decoder_inputs
from native_speaker_batches import native_batches, speaker_pairs


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    folder=root/'outputs/dicow-independent-ami-ihm-oracle-native'
    part=folder/'group-00002/attempt-002'
    decode=part/'decode'
    with (folder/'.decode.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        assert json.loads((part/'failed.json').read_bytes())=={'returncode':127}
        log=part/'decode.log'
        lines=log.read_text().splitlines()
        assert lines[-1].endswith('line 64: training.save_visualizations=false: command not found')
        assert lines[-2].startswith('Metrics ') and sum(l.startswith('Metrics ') for l in lines)==1
        assert any('28/28' in l and '100%' in l for l in lines)
        reported=ast.literal_eval(lines[-2].removeprefix('Metrics '))
        sources=[subprocess.check_output(['git','-C',base,'show',r+':own/baseline/recipes/dicow_paper.sh'])
                 for r in ('4a04cc2ae','9f3e48525')]
        tail=sources[1][len(sources[0]):].decode()
        assert tail.lstrip().startswith('\\\n "training.save_visualizations=false"')
        ref=reference_path('ami/ami-ihm-mix_cutset_test')
        original=cuts(ref)
        groups=list(native_batches(original,1))
        assert groups[-1]==(2,16)
        rows=cuts(part/'reference.jsonl.gz')
        assert rows==original[2:] and len(speaker_pairs(rows))==28
        verify_decoder_inputs(part,part/'reference.jsonl.gz',rows,None)
        runtime=json.loads((decode/'runtime.json').read_bytes())
        assert runtime['python']==str(root/'env/dicow-independent/bin/python')
        assert runtime['git']==json.loads((base/'locks/sources.json').read_bytes())['ts-asr']['commit']
        assert runtime['weights']==json.loads((base/'locks/hub.json').read_bytes())['dicow']['revision']
        assert sha(Path(runtime['source'])/'src/models/dicow/decoding.py')==runtime['ctc_implementation_sha256']
        lock={r['session']:r for r in json.loads((base/'evidence/inputs/ami-recordings.json').read_bytes()) if r['channel']=='ihm'}
        table,=decode.rglob('all_session_wer.csv')
        with table.open() as stream:
            scored={r['session_id']:r for r in csv.DictReader(stream)}
        assert set(scored)=={r['recording']['id'] for r in rows}
        inputs={}
        for row in rows:
            rec=row['recording']
            uid=rec['id']
            wav=Path(rec['sources'][0]['source'])
            raw=sha(wav)
            assert raw==lock[uid.split('_',1)[1]]['sha256']
            files=table.parent/'wer'/uid
            hyp=Path(scored[uid]['tcp_wer_hyp_json'])
            assert hyp==files/'tcp_wer_hyp.json' and hyp.is_file()
            inputs[uid]=dict(wav_sha256=raw,outputs={name:sha(files/name) for name in
                             ('ref.json','tcp_wer_hyp.json','tc_orc_wer_hyp.json')})
        counts={}
        for name in ('cp','tcp'):
            for field in ('errors','length','substitutions','insertions','deletions'):
                k=name+'_'+field
                counts[k]=sum(int(r[k]) for r in scored.values())
                assert counts[k]==reported['test_reference_'+k]
        receipt=dict(report=str(table.relative_to(part)),sha256=sha(table))
        evidence=dict(reason='Completed native scoring before a different shell statement exited 127.',
                      error=lines[-1],log_sha256=sha(log),original_failed_receipt_sha256=sha(part/'failed.json'),
                      previous_script_sha256=[hashlib.sha256(v).hexdigest() for v in sources],
                      old_script_length=len(sources[0]),new_bytes_at_old_end=tail,
                      elapsed_seconds=reported['test_reference_runtime'],recordings=inputs,counts=counts)
        for path,content in [(base/'evidence/inputs/dicow-independent-ami-shell-recovery.json',evidence),
                             (part/'completed.json',receipt)]:
            if path.exists():
                assert json.loads(path.read_bytes())==content
            else:
                tmp=path.with_suffix('.pending')
                tmp.write_text(json.dumps(content,indent=2)+'\n')
                tmp.replace(path)
        print(len(scored),counts,reported['test_reference_runtime'])


if __name__=='__main__':
    main()
