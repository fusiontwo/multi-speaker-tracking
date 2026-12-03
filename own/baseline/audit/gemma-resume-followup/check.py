"""Foreground offline integration check. Run with run.sh inside the 6 GiB CPU scope."""
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import tempfile
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
RECIPE = BASE / 'recipes/phasecoder_llm_20261202'
LIVE = BASE / '.artifacts/outputs/phasecoder-llm-20261202'
sys.path.insert(0, str(RECIPE))


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def scope():
    group = Path('/sys/fs/cgroup') / Path('/proc/self/cgroup').read_text().strip().split('::')[1].lstrip('/')
    assert os.sched_getaffinity(0) == {8, 9} and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert int((group/'memory.max').read_text()) == 6*2**30 and (group/'memory.swap.max').read_text().strip() == '0'
    assert os.environ['HF_HUB_OFFLINE'] == os.environ['TRANSFORMERS_OFFLINE'] == '1'
    return group


def fixture(action, out, plan):
    import numpy as np
    import torch
    import pllm_gemma3n as G
    import pllm_model as M
    import pllm_train as T

    torch.set_num_threads(2)
    tiny = G.tiny_config
    def small():
        cfg = tiny()
        cfg.text_config.vocab_size = 1024
        cfg.text_config.vocab_size_per_layer_input = cfg.vision_config.vocab_offset = 768
        cfg.audio_config.vocab_offset = cfg.eoa_token_id = 896
        cfg.boa_token_id, cfg.audio_token_id = 600, 897
        return cfg
    G.tiny_config = small
    model_dir = plan.parent / 'random-fixture'
    if action == 'build':
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import Gemma3nForConditionalGeneration, PreTrainedTokenizerFast
        G._stub_vision()
        torch.manual_seed(21)
        model = Gemma3nForConditionalGeneration(small())
        model.save_pretrained(model_dir)
        vocab = {'<pad>':0, '<unk>':1, '<bos>':2, '<unused0>':7, '<unused1>':8, '<start_of_turn>':105,
                 '<end_of_turn>':106, 'Locate':300, 'Where':301, 'left':302, 'user':303, 'model':304, '.':305, '?':306}
        used = set(vocab.values())
        vocab.update({f'<fixture{i}>': i for i in range(1024) if i not in used})
        tokenizer = Tokenizer(WordLevel(vocab, unk_token='<unk>'))
        tokenizer.pre_tokenizer = Whitespace()
        PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token='<unk>', pad_token='<pad>',
                               bos_token='<bos>').save_pretrained(model_dir)
        return
    G.SPATIAL_PH = 868
    encode = G.encode_example
    def encode_small(*args):
        prompt, answer = encode(*args)
        remap = {256000:600, 262273:897, 262272:896}
        return [remap.get(x,x) for x in prompt], answer
    G.encode_example = encode_small
    G.C.PROMPTS = {'T1': {'system':'Locate.'}}
    T.ACCUM = 2
    class Store:
        def __init__(self, split):
            self.scenes = {'scene':{'qa':[dict(task='T1', user='Where?', answer='left')]}}
        def dry_mono(self, sid):
            # Exercise both extra RNG streams as well as real LoRA dropout.
            return np.float32(random.random()+0.1)*np.random.standard_normal(8192).astype(np.float32)
        def spatial(self, sid):
            return torch.randn(188,256)
    M.Store = Store
    if action == 'placement':
        # meta makes an accidental parent traversal observable without touching an accelerator:
        # a table that moved to meta cannot be copied back to CPU.
        model, *_ = G.load_backbone(str(model_dir),'meta',True)
        ple = model.model.language_model.embed_tokens_per_layer
        assert ple.emb.weight.device.type == 'cpu' and model.model.language_model.embed_tokens.weight.is_meta
        assert ple(torch.tensor([0,1])).is_meta
        indices = torch.tensor([[0,3,700]])
        native, *_ = G.load_backbone(str(model_dir),'cpu',False)
        wrapped, *_ = G.load_backbone(str(model_dir),'cpu',True)
        assert torch.equal(native.model.language_model.embed_tokens_per_layer(indices),
                           wrapped.model.language_model.embed_tokens_per_layer(indices))
        return
    saved = torch.save
    current = {}
    init = G.SpatialGemma3n.__init__
    def capture(self, *args, **kw):
        init(self,*args,**kw)
        current['S'] = self
        current['frozen'] = {n:p.detach().clone() for n,p in self.model.named_parameters() if not p.requires_grad}
        current['buffers'] = {n:b.clone() for n,b in self.model.model.audio_tower.named_buffers()}
        current['trainable'] = {n:p.detach().clone() for n,p in self.model.named_parameters() if p.requires_grad}
        current['projector'] = {n:p.detach().clone() for n,p in self.proj.named_parameters()}
    G.SpatialGemma3n.__init__ = capture
    class KillDuringWrite:
        def __init__(self, stream):
            self.stream = stream
        def write(self, data):
            n = self.stream.write(data)
            self.stream.flush()
            os.fsync(self.stream.fileno())
            if n:
                os.kill(os.getpid(), signal.SIGKILL)
            return n
        def flush(self):
            self.stream.flush()
    def save(payload, stream, *args, **kw):
        if action == 'kill' and payload['state']['global_step'] == 2:
            stream = KillDuringWrite(stream)
        return saved(payload, stream, *args, **kw)
    real_step = torch.optim.AdamW.step
    steps = []
    def step(opt,*args,**kw):
        S = current['S']
        lm = S.model.model.language_model
        assert lm.training and S.proj.training and not S.model.model.audio_tower.training
        assert not S.model.model.embed_audio.training and not S.model.model.vision_tower.training
        trainable = dict((n,p) for n,p in S.model.named_parameters() if p.requires_grad)
        assert all(n.startswith('model.language_model.') and '.lora_' in n for n in trainable)
        assert all(p.grad is None for p in S.model.parameters() if not p.requires_grad)
        assert {id(p) for g in opt.param_groups for p in g['params']} == {id(p) for p in [*trainable.values(),*S.proj.parameters()]}
        dropout = [m for m in lm.modules() if isinstance(m,torch.nn.Dropout) and m.p==0.1]
        assert dropout and all(m.training for m in dropout)
        nz = [n for n,p in trainable.items() if p.grad is not None and p.grad.abs().sum().item()>0]
        assert all(torch.isfinite(p.grad).all() for p in trainable.values() if p.grad is not None)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in S.proj.parameters())
        steps.append(dict(lora_A_nonzero=sum('.lora_A.' in n for n in nz), lora_B_nonzero=sum('.lora_B.' in n for n in nz)))
        return real_step(opt,*args,**kw)
    argv = ['--model-dir',str(model_dir),'--device','cpu','--ple-on-cpu','--plan',str(plan),'--out',str(out)]
    if action == 'stop':
        argv += ['--max-steps','1']
    with patch.object(torch,'save',save), patch.object(torch.optim.AdamW,'step',step):
        G.cmd_train(argv)
    if not current:
        return
    S = current['S']
    for n,p in S.model.named_parameters():
        if not p.requires_grad:
            assert torch.equal(p,current['frozen'][n]), n
    for n,b in S.model.model.audio_tower.named_buffers():
        assert torch.equal(b,current['buffers'][n]), n
    for n,p in S.proj.named_parameters():
        assert not torch.equal(p,current['projector'][n]), n
    changed = [n for n,p in S.model.named_parameters() if p.requires_grad and not torch.equal(p,current['trainable'][n])]
    assert any('.lora_B.' in n for n in changed) and (len(steps)==1 or any('.lora_A.' in n for n in changed))
    (out/f'{action}.json').write_text(json.dumps(dict(gradients=steps, changed_lora=len(changed),
        trainable_language_tensors=len(current['trainable']), frozen_tensors_compared=len(current['frozen']),
        audio_buffers_compared=len(current['buffers']), projector_tensors_changed=len(current['projector']))))


def compare(a,b):
    import torch
    if torch.is_tensor(a):
        assert torch.equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        assert a==b


def main():
    group = scope()
    if len(sys.argv)>1:
        fixture(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]))
        return
    import torch
    tiny_runs = LIVE/'gemma/tiny-dryrun'
    before = {p.name:sha(p) for p in tiny_runs.iterdir() if p.is_file()}
    def launch(action,out,plan):
        r = subprocess.run([sys.executable,'-I','-B',__file__,action,out,plan])
        if action=='kill':
            assert r.returncode == -signal.SIGKILL,r.returncode
        else:
            r.check_returncode()
    def load(out):
        return torch.load(out/'resume.pt', map_location='cpu', weights_only=False)
    def log(out):
        return [json.loads(l) for l in (out/'train.jsonl').read_text().splitlines()]
    with tempfile.TemporaryDirectory(dir=HERE) as temp:
        folder=Path(temp)
        plan=folder/'plan.json'
        share={'T1':1,'T2':0,'T3':0,'T4':0}
        plan.write_text(json.dumps({'stages':[{'steps':2,'share':share},{'steps':1,'share':share}]}))
        full,broken,limited = (folder/k for k in ('full','broken','limited'))
        launch('build',full,plan)
        launch('placement',full,plan)
        launch('control',full,plan)
        launch('kill',broken,plan)
        assert load(broken)['state']['global_step']==1 and (broken/'resume.pt.tmp').stat().st_size>0
        assert [r['step'] for r in log(broken)]==[1,2]
        launch('continue',broken,plan)
        launch('stop',limited,plan)
        assert load(limited)['state']['global_step']==1 and not load(limited)['state']['done']
        launch('continue',limited,plan)
        control=load(full)
        assert control['state']==dict(stage=2,step_in_stage=0,global_step=3,done=True)
        for out in (broken,limited):
            recovered=load(out)
            for k in ('proj','lora','opt','state','rng','plan'):
                compare(control[k],recovered[k])
            assert [(r['step'],r['stage'],r['loss']) for r in log(out)] == [(r['step'],r['stage'],r['loss']) for r in log(full)]
            assert recovered['log_end']==(out/'train.jsonl').stat().st_size
        finished_hash=sha(broken/'resume.pt')
        launch('done',broken,plan)
        assert finished_hash==sha(broken/'resume.pt')
        inference={}
        for mode in ('baseline','sft'):
            output=folder/f'{mode}.jsonl'
            cmd=[sys.executable,'-I','-B',RECIPE/'pllm_gemma3n.py','eval','--model-dir','tiny','--device','cpu',
                 '--ple-on-cpu','--split','test','--limit','2','--max-new','8','--out',output]
            if mode=='sft':
                cmd+=['--ckpt',tiny_runs/'resume.pt']
            subprocess.run(cmd,check=True)
            assert sha(output)==before[f'eval-{mode}-test-limit2.jsonl']
            inference[mode]=sha(output)
        assert before=={p.name:sha(p) for p in tiny_runs.iterdir() if p.is_file()}
        proof=dict(script_sha256=sha(RECIPE/'pllm_gemma3n.py'), affinity=sorted(os.sched_getaffinity(0)),
                   memory_max=int((group/'memory.max').read_text()), cgroup_peak=int((group/'memory.peak').read_text()),
                   memory_events=(group/'memory.events').read_text(),torch=torch.__version__,cuda_visible=os.environ['CUDA_VISIBLE_DEVICES'],
                   fixture='local random save_pretrained Gemma3n + WordLevel tokenizer, real bf16 from_pretrained branch, 1024-entry vocabulary, 188 spatial + 188 audio tokens, two microbatches per step',
                   attempts=['uninterrupted','SIGKILL during step-2 torch.save then fresh process','--max-steps 1 then fresh process'],
                   rollback_step=1, identical_checkpoint_fields=['proj','lora','opt','state','rng','plan'],
                   identical_losses=[r['loss'] for r in log(full)], completed_state=control['state'],
                   gradients_and_freezes=json.loads((full/'control.json').read_text()),cpu_ple_parent_meta_transfer=True,
                   old_tiny_artifact_hashes=before, byte_identical_inference=inference)
        print(json.dumps(proof,indent=2))
        (HERE/'validation.json').write_text(json.dumps(proof,indent=2)+'\n')


if __name__=='__main__':
    main()
