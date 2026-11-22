from pathlib import Path
import urllib.request, hashlib, json, subprocess, concurrent.futures
PAPERS={
 'beyond_der':'https://arxiv.org/pdf/2609.27315',
 'patse':'https://arxiv.org/pdf/2606.29497',
 'mca_dcf_ds':'https://www.isca-archive.org/interspeech_2026/niu26b_interspeech.pdf',
 'raise':'https://www.isca-archive.org/interspeech_2026/lin26i_interspeech.pdf',
 'phasecoder':'https://raw.githubusercontent.com/mlresearch/v306/main/assets/dementyev26a/dementyev26a.pdf',
 'arraydps':'https://raw.githubusercontent.com/mlresearch/v267/main/assets/xu25f/xu25f.pdf',
 'spatialnet':'https://arxiv.org/pdf/2307.16516'}
REPOS={'nbss':'https://github.com/Audio-WestlakeU/NBSS','dcf_ds':'https://github.com/rywang99/DCF-DS','phasecoder':'https://github.com/google-deepmind/phasecoder','arraydps':'https://github.com/ArrayDPS/ArrayDPS'}
def paper(k,u):
 p=Path('docs/papers')/(k+'.pdf'); r={'name':k,'url':u}
 try:
  with urllib.request.urlopen(u,timeout=60) as f: data=f.read()
  if not data.startswith(b'%PDF'): raise ValueError('Not PDF')
  p.write_bytes(data); r.update(bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),status='downloaded')
  subprocess.run(['pdftotext','-layout',str(p),str(p.with_suffix('.txt'))],check=True)
 except Exception as e:r.update(status='failed',error=str(e))
 return r
def repo(k,u):
 p=Path('vendor')/k
 r={'name':k,'url':u}
 try:
  if not p.exists():subprocess.run(['git','clone','--depth','1',u,str(p)],capture_output=True,check=True,timeout=180)
  r['commit']=subprocess.check_output(['git','-C',str(p),'rev-parse','HEAD'],text=True).strip();r['status']='cloned'
 except Exception as e:r.update(status='failed',error=str(e))
 return r
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
  fs=[ex.submit(paper,k,u) for k,u in PAPERS.items()]+[ex.submit(repo,k,u) for k,u in REPOS.items()]
  out=[f.result() for f in fs]
 Path('results/logs/source_acquisition.json').write_text(json.dumps(out,indent=2)); print(json.dumps(out,indent=2))
