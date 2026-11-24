"""Resolve live paper-to-code symbols and hash the complete frozen files and release checkouts."""
import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import torch
from scripts.independent_audit_sources import MAP, PAPERS
from evaluation.io import digest

ADDITIONS = {
    'PhaseCoder': [
        ('Sec. 3, released time and class axes','baselines/phasecoder/run.py','main','registered WAV and geometry CLI, call shared 4000-sample extractor'),
        ('Sec. 3.2, weighted three-head CE','baselines/phasecoder/train.py','objective,update','local trainer only; official checkpoint used in inference')],
    'ArrayDPS': [
        ('App. D, optimizer and current runtime','baselines/arraydps/train_prior.py','load_learner,main','training-only compatibility patch on the original learner; both paper subsets'),
        ('App. D Eqs. 59-62, EDM and EMA','vendor/arraydps/src/learner.py','Learner.train_step,Learner.update_ema_weights','unchanged numerical training step; wrapper changes iterator and restart'),
        ('App. D, preconditioning','vendor/arraydps/src/sde.py','VE_Sde_Elucidating.denoiser','official EDM skip and U-Net combination')],
    'MCA-DCF-DS':[
        ('Eqs. 2–5, unclamped label','baselines/mca_dcf_ds/paper_objective.py','ratio_mask_target,paper_joint_loss','equation control; fitted local transfer has additional noise supervision'),
        ('Fig. 1(d), estimated-RTTM indexing','vendor/dcf_ds/local_gb/decode_dcfds_taslp_os.py','get_rttm','real segments; integer speaker slot, hundredth-second duration gate')],
    'SpatialNet': [('IV, deployed utterance evaluation','baselines/spatialnet/infer_milestone.py','extract','4 s windows, continuity and energy-only output choice')],
    'PATSE': [('Sec. 3, fine-tuned weights','baselines/patse/supervised_inference.py','load_supervised','strict full PATSE state after TIGER initialization')],
    'Beyond DER':[('Sec. IV, deployed checkpoint','baselines/beyond_der/run.py','load_checkpoint,infer','strict trained-state restore, full-record forward and thresholded activity')]
}
EVIDENCE={
    'SpatialNet':'spatial_parity.json, model_gradients.json, spatial_test.json, spatial_release_score.json',
    'MCA-DCF-DS':'mca/mask_diagnosis.json, mca_tcpwer.json, mca_asr_replay.json, submodule_parity.json, model_gradients.json',
    'PATSE':'patse.json, spatial_equations.json, submodule_parity.json, model_gradients.json',
    'Beyond DER':'beyond.json, beyond_batch_fix.json, beyond_capacity.json, real_rescores.json, model_gradients.json',
    'PhaseCoder':'phasecoder/native_restore.json, phasecoder/cli_and_gradient.json, phasecoder/results.json, phasecoder/physical_tasks.json',
    'ArrayDPS':'arraydps/scene0/release_pair.json, arraydps/scores_v3.json, array_train.json, real_array.json'
}


def git(repo,*args):
    return subprocess.check_output(['git','-C',str(repo),*args])


def index(out):
    rows=[]; files={}; repos={}
    for model, block in MAP.items():
        entries=[r.split('|') for r in block.strip().splitlines()]+ADDITIONS[model]
        for section, name, symbols, role in entries:
            file=Path(name)
            if 'Azimuth-bin audit' in section:
                role='signed decode chosen after prior LOCATA failure; fixed before new synthetic test'
            tree=ast.parse(file.read_bytes())
            for symbol in symbols.split(','):
                node=tree
                for part in symbol.split('.'):
                    node=next(n for n in node.body if getattr(n,'name',None)==part)
                rows.append([model,PAPERS[model][1],section,name,symbol,node.lineno,role,EVIDENCE[model]])
            files[name]=digest(file)
    with (out/'paper_to_code.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(('model','primary','paper_section','file','symbol','line','path_and_scope','evidence'))
        w.writerows(rows)
    for name, extra in {
        'phasecoder':['README.md','phasecoder_jax/model_hparams.py','colabs/localization_demo_colab.ipynb','requirements.txt'],
        'arraydps':['start.sh','train.py','separate.py','conf/conf_libritts_unet1d_attention_8k.yaml','src/dataset_libritts.py','src/models/unet_wav.py'],
        'nbss':['README.md','SharedTrainer.py','configs/SpatialNet.yaml','generate_rirs.py','models/io/loss.py','models/io/norm.py'],
        'dcf_ds':['README.md','multi_decode_dcfds_taslp_opensource.sh','local_gb/model_S2S_weight_input_DIM_css_conformer_noise_maskloss_dia_jointrain_800_stage2_sc.py'],
        'tiger':['audio_train.py','inference_speech.py','README.md'],
        'nsd_ms2s':['README.md'],'cacgmm_refinement':['README.md'],'libricss_official':['README.md'],
        'notsofar_challenge':['configs/inference/inference_v1.yaml','asr/asr.py']}.items():
        repo=Path('vendor')/name
        repos[name]=dict(commit=git(repo,'rev-parse','HEAD').decode().strip(),origin=git(repo,'remote','get-url','origin').decode().strip())
        for path in extra:
            files[str(repo/path)]=digest(repo/path)
        for path in files:
            f=Path(path)
            if f.is_relative_to(repo):
                assert f.read_bytes()==git(repo,'show','HEAD:'+str(f.relative_to(repo))), f
    refs={p.stem:digest(p) for p in Path('docs/papers').glob('*.pdf') if p.stem in {
        'dcf_ds','tiger','eend_ta','eend_summary','eend_conformer','eend_chunk_shuffle','si_ssd',
        'patse','beyond_der','mca_dcf_ds','arraydps','phasecoder','spatialnet'}}
    (out/'sources.json').write_text(json.dumps(dict(upstream=repos,paper_sha256=refs,files=files),indent=2)+'\n')


def filesum(path):
    if path.is_file():
        return dict(bytes=path.stat().st_size,sha256=digest(path))
    h=hashlib.sha256(); files={}
    for f in sorted(p for p in path.rglob('*') if p.is_file()):
        rel=str(f.relative_to(path))
        files[rel]=filesum(f)
        h.update(rel.encode())
        with f.open('rb') as stream:
            while chunk:=stream.read(1024*1024):
                h.update(chunk)
    return dict(sha256=h.hexdigest(),bytes=sum(r['bytes'] for r in files.values()),files=files)


def checkpoints(out):
    weights={}
    with Path('configs/preserved_six_weights.csv').open() as registered:
        rows=list(csv.DictReader(registered))
    extra=list(Path('checkpoints').glob('beyond_der_local_*/averaged.pt'))+[
        Path('checkpoints/tiger/model.safetensors'),Path('checkpoints/dcf_ds/SC_DCF_DS.model'),
        Path('results/metrics/baseline_qualification/patse/room_71.pt'),
        Path('results/metrics/mca_reconstructed_teacher/selected.pt')]
    for row in rows:
        row['config_observed']=digest(row['config'])
        assert row['config_observed']==row['config_sha256']
    for path in dict.fromkeys([Path(r['checkpoint']) for r in rows]+sorted(extra)):
        record=filesum(path)
        weights[str(path)]=record
        if path.suffix=='.pt':
            ck=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
            record['top_level_keys']=list(ck)
            record['tensor_counts']={k:len(ck[k]) for k in ('model','ema_weights','state_dict','mc','nsd') if k in ck}
            record['nonfinite_tensor_count']={}
            for key in record['tensor_counts']:
                values=ck[key] if isinstance(ck[key],list) else ck[key].values()
                record['nonfinite_tensor_count'][key]=sum(1 for t in values if torch.is_tensor(t) and t.is_floating_point() and not torch.isfinite(t).all())
                assert record['nonfinite_tensor_count'][key]==0
            record['steps']={k:ck[k] for k in ('training_steps','updates','step','epoch') if isinstance(ck.get(k),int)}
            del ck
    for row in rows:
        assert row['sha256']==weights[row['checkpoint']]['sha256']
    registry=Path('configs/active_baselines.json')
    models=json.loads(registry.read_text())['models']
    receipts={
        'spatialnet':('epoch_001.json','checkpoint_sha256','SpatialNet'),
        'mca_dcf_ds':('mca_spatial_repair/summary.json','checkpoint_sha256','MCA-DCF-DS'),
        'patse':('patse/selected.json','sha256','PATSE'),
        'beyond_der':('inference_profile.json','checkpoint_sha256','Beyond DER'),
        'phasecoder':('phasecoder_smoke.json','checkpoint_tree_sha256','PhaseCoder'),
        'arraydps':('release_cli.json','weights','ArrayDPS')}
    by_id={model['id']:model for model in models}
    for model_id,(suffix,key,label) in receipts.items():
        model=by_id[model_id]
        receipt,=[path for path in model['evidence'] if path.endswith(suffix)]
        row=next(r for r in rows if r['model']==label)
        assert json.loads(Path(receipt).read_text())[key]==weights[row['checkpoint']]['sha256']
        row.update(registry_receipt=receipt,training=model['training'],inference=model['inference'])
    (out/'checkpoints.json').write_text(json.dumps(dict(registered=rows,weights=weights,
        directory_hash='sorted relative UTF-8 paths followed by original file bytes',
        python=platform.python_version(),torch=torch.__version__,gpu=torch.cuda.get_device_name(0)),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    ns=p.parse_args()
    torch.set_num_threads(2)
    index(ns.output)
    checkpoints(ns.output)
