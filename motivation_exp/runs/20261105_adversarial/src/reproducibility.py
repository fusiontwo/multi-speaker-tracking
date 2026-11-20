import json,hashlib,subprocess,time,csv,re
from pathlib import Path
R=Path(__file__).resolve().parents[1];B=R.parents[1]
def run(cmd):
 p=subprocess.run(cmd,cwd=B,capture_output=True,text=True);return dict(command=cmd,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
 return h.hexdigest()
audit=json.loads((R/'results/audit/environment.json').read_text());legacy={p:sha(Path(p))==h for p,h in audit['legacy_reports_sha256'].items()};assert all(legacy.values())
out=dict(completed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),git_head=run(['git','rev-parse','HEAD']),git_status_project=run(['git','status','--short','--',str(B)]),legacy_report_hashes_unchanged=legacy,original_environment=run([str(B/'.venv/bin/pip'),'freeze']),run_environment=run([str(R/'.venv/bin/pip'),'freeze']),gpu_final=run(['nvidia-smi']),disk=run(['df','-h',str(R)]),mixer_final=run(['amixer','-c','UMA16v2','contents']),seeds=dict(experimental=20261105,legacy_spectral_clustering=1234,cuda_deterministic_kernels_forced=False),paid_api=False,external_compute=False,large_scale_training=False)
out['third_party_commits']={d.name:run(['git','-C',str(d),'rev-parse','HEAD']) for d in (R/'third_party').iterdir() if (d/'.git').exists()}
out['source_sha256']={str(p.relative_to(R)):sha(p) for p in list((R/'src').glob('*.py'))+list((R/'tests').glob('*.py'))}
out['model_download_metadata']={str(p.relative_to(R)):p.read_text() for p in (R/'data/models').glob('*/.cache/huggingface/download/*.metadata')}
out['local_reused_llm_config_sha256']=sha(Path('/home/yereum/proj/ship_ai_delivery/20261102_execution_rehearsal/generation_commands/hf/Qwen2.5-3B-Instruct/config.json'))
out['timing_caveats']=['CUDA model inference runs sequenced, but no exclusive host reservation or locked GPU clock.','Separate preprocessing/model loading/data download costs retained in logs; warm inference runtime is not wall-clock task duration.','Decision policies use cached measured action trace replay; actual live cancellation/p99 queueing not measured.','LLM first pass used transformers4.51.3 for cached Qwen2.5; Qwen3/DiCoW used4.55.0 after isolated upgrade.']
(R/'results/audit/reproducibility.json').write_text(json.dumps(out,indent=2))
manifest=json.loads((R/'results/literature/comparison.json').read_text());assert len(manifest)==30
artifact_hashes={str(p.relative_to(R)):sha(p) for folder in ['reports','experiments','plots'] for p in (R/folder).rglob('*') if p.is_file()}
(R/'results/audit/artifact_hashes.json').write_text(json.dumps(artifact_hashes,indent=2))
# Resolve all local Markdown links; report failures without following external links.
bad=[]
for p in list((R/'reports').glob('*.md'))+[R/'README.md']:
 for target in re.findall(r'\]\(([^)]+)\)',p.read_text()):
  if '://' in target or target.startswith('#'):continue
  q=(p.parent/target.split('#')[0]).resolve()
  if not q.exists():bad.append(dict(file=str(p),target=target))
(R/'results/audit/link_check.json').write_text(json.dumps(dict(broken=bad),indent=2));print('Legacy reports unchanged:',all(legacy.values()),'Broken local links:',len(bad))
if bad:raise RuntimeError(bad)
