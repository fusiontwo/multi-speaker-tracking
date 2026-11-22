"""Capture exact local code, upstream commits, dependency inventories and hardware."""
from pathlib import Path
import subprocess,json,hashlib,platform,sys,datetime
ROOT=Path(__file__).resolve().parents[1]
def command(argv):
 r=subprocess.run(argv,cwd=ROOT,text=True,capture_output=True);return {'command':argv,'returncode':r.returncode,'stdout':r.stdout.strip(),'stderr':r.stderr.strip()}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  while b:=f.read(1024*1024):h.update(b)
 return h.hexdigest()
def source_hashes():
 code={}
 for d in ['baselines','evaluation','experiments','scripts','configs','tests','docs']:
  for p in (ROOT/d).rglob('*'):
   if p.is_file() and (p.suffix in ['.py','.json','.yaml','.sh','.md','.service'] or p.name.startswith('requirements') and p.suffix=='.txt'):
    code[str(p.relative_to(ROOT))]=sha(p)
 for p in [ROOT/'README.md',ROOT/'pytest.ini',*ROOT.glob('requirements*.txt')]:
  code[str(p.relative_to(ROOT))]=sha(p)
 return dict(sorted(code.items()))
def main():
 repos={p.name:dict(commit=command(['git','-C',str(p),'rev-parse','HEAD']),remote=command(['git','-C',str(p),'remote','get-url','origin']),status=command(['git','-C',str(p),'status','--porcelain'])) for p in (ROOT/'vendor').iterdir() if (p/'.git').exists()}
 source_packages={}
 for manifest in (ROOT/'vendor').glob('*/source_manifest.json'):
  source_packages[manifest.parent.name]=dict(manifest=str(manifest.relative_to(ROOT)),sha256=sha(manifest),content=json.loads(manifest.read_text()))
 code=source_hashes()
 snapshot_path=ROOT/'results/logs/own_source_snapshot.json'
 snapshot=json.loads(snapshot_path.read_text()) if snapshot_path.exists() else None
 if snapshot is not None:
  manifest=ROOT/snapshot['manifest']
  assert sha(manifest)==snapshot['manifest_sha256']
  assert json.loads(manifest.read_text())['source_hashes']==code, 'Source changed after Git snapshot; create a new snapshot.'
  assert command(['git','-C',str(ROOT/snapshot['repository']),'rev-parse','HEAD'])['stdout']==snapshot['commit']
 workspace_git=dict(root=command(['git','rev-parse','--show-toplevel']),
                    parent_head=command(['git','rev-parse','HEAD']),
                    baseline_status=command(['git','status','--short','--','.']),
                    tracked_baseline_files=command(['git','ls-files','--','.']))
 result=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),platform=platform.platform(),python=sys.version,
  hardware=command(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv']),repos=repos,source_packages=source_packages,source_hashes=code,
  environments={p:command([str(ROOT/p/'bin/python'),'-c','import sys;print(sys.version);print(sys.prefix);print(sys.base_prefix)']) for p in ['.venv','.venv-gpu','.venv-phasecoder']},
  kaldi_environment=dict(explicit_lock='results/logs/environment_kaldi.explicit.txt',
   sha256=sha(ROOT/'results/logs/environment_kaldi.explicit.txt'),
   package='conda-forge kaldi5.5.1172 cpu_ha6a0dec_2'),
  octave_environment=dict(explicit_lock='results/logs/environment_octave.explicit.txt',
   sha256=sha(ROOT/'results/logs/environment_octave.explicit.txt'),
   activation='OCTAVE_HOME set to the .octave prefix as required by package activation script'),
  precision_note='ArrayDPS float32; PhaseCoder published float32 arrays; CPU Whisper int8; defaults/determinism are recorded per run. Seed does not guarantee bitwise CUDA equivalence.',
  workspace_git=workspace_git,own_git_commit=snapshot['commit'] if snapshot else None,
  own_source_snapshot=snapshot,
  own_version='Exact source/configuration/documentation snapshot in a separate local Git repository; parent workspace repository is unchanged.' if snapshot else 'SHA256 manifest only; enclosing repository HEAD does not version the untracked baseline workspace',
  raw_data_note='All WAV headers inventoried and annotation files hashed. Entire raw audio corpus not hashed; each evaluated segment is identified by file paths and sample ranges.')
 (ROOT/'results/logs/reproducibility.json').write_text(json.dumps(result,indent=2))
 print('Captured',len(repos),'upstream commits and',len(code),'source hashes')
if __name__=='__main__':main()
