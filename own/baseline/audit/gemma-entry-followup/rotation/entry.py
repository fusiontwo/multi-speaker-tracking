"""Exercise the two Gemma CLI arms on actual supplemental rows with an ephemeral random decoder."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import HERE, OUT, ROOT, rot, run, write


def main():
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(CUDA_VISIBLE_DEVICES='', HF_HOME=tmp, HF_TOKEN_PATH=tmp+'/unused',
                          HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1')
        import torch
        import pllm_gemma3n as G
        import pllm_model as M
        torch.set_num_threads(2)
        config,encode=G.tiny_config,G.encode_example
        def small():
            cfg=config()
            cfg.text_config.vocab_size=1024
            cfg.text_config.vocab_size_per_layer_input=cfg.vision_config.vocab_offset=768
            cfg.audio_config.vocab_offset=cfg.eoa_token_id=896
            cfg.boa_token_id,cfg.audio_token_id=600,897
            return cfg
        def compact(*args):
            prompt,answer=encode(*args)
            remap={256000:600,262273:897,262272:896}
            return [remap.get(v,v) for v in prompt],answer
        with (patch.object(G,'tiny_config',small),patch.object(G,'encode_example',compact),patch.object(G,'SPATIAL_PH',868),
              patch.object(M,'load',side_effect=AssertionError('unexpected backbone loader'))):
            model,*_=G.load_backbone('tiny','cpu',True)
            spatial=G.SpatialGemma3n(model)
            ck=Path(tmp)/'random.pt'
            torch.save(dict(state=dict(done=True),proj=spatial.proj.state_dict(),
                            lora={k:p for k,p in model.model.language_model.named_parameters() if p.requires_grad}),ck)
            del spatial,model
            tests=[]
            checked={}
            for split in ('test','rsl'):
                for arm in rot.PAIR:
                    scenes,items=run.cases(ROOT,split,arm)
                    store=G.RotationStore(split,scenes)
                    reader=rot.Inputs(ROOT,split,arm,store)
                    for sid,qi,_ in items:
                        reader.spatial(sid,qi,store.eval_mono(sid))
                    checked[f'{split}/{arm}']=len(items)
            # Tampering with the tracker or using a different mono must fail before the projector.
            wrong=store.eval_mono(sid).copy()
            wrong[0]+=1.
            try:
                reader.spatial(sid,qi,wrong)
            except ValueError:
                pass
            else:
                raise AssertionError('modified mono accepted')
            for split in ('test','rsl'):
                _,items=run.cases(ROOT,split,rot.PAIR[0])
                for null in (False,True):
                    offset=next(i for i,(_,_,q) in enumerate(items) if q['task']=='T4' and (q['target_source'] is None)==null)
                    pairs=[]
                    for arm in rot.PAIR:
                        out=Path(tmp)/f'{arm}-{split}-{offset}.jsonl'
                        with contextlib.redirect_stdout(io.StringIO()):
                            G.cmd_eval(['--model-dir','tiny','--device','cpu','--ple-on-cpu','--ckpt',str(ck),
                                        '--split',split,'--condition',arm,'--limit','1','--offset',str(offset),
                                        '--max-new','1','--out',str(out)])
                        row=json.loads(out.read_text())
                        _,planned=run.cases(ROOT,split,arm)
                        run.validate_chunk(['fixture-run',split,arm,offset],[row],planned[offset:offset+1])
                        pairs.append(row)
                    a,b=pairs
                    assert (a['id'],a['qa'],a['mono_sha'],a['reference'])==(b['id'],b['qa'],b['mono_sha'],b['reference'])
                    assert a['prompt_sha']!=b['prompt_sha']
                    tests.append(dict(split=split,id=a['id'],qa=a['qa'],null_target=null,
                                      same_mono=True,changed_prompt=True,changed_projected=a['projected_sha']!=b['projected_sha']))
    write(HERE/'store-check.json',dict(matched_all_frozen_row_hashes=checked, rejected_modified_mono=True))
    write(HERE/'entry.json',dict(random_cpu_generation_calls=2*len(tests),max_new_tokens=1,paired_checks=tests))


if __name__=='__main__':
    main()
