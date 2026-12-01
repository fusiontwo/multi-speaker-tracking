import hashlib, subprocess
from pathlib import Path
ROOT = Path('/home/yereum/speech-official-XyMSS1'); REPO = ROOT/'src/community'; C='a1ed3bb0440d33d18622e1cb6b138431cfaf4f7a'
blobs={l.split('\t',1)[1]: l.split()[2] for l in subprocess.check_output(['git','-C',str(REPO),'ls-tree','-r',C,'src/pyannote/audio']).decode().splitlines()}
gs=lambda b: hashlib.sha1(b'blob %d\0'%len(b)+b).hexdigest()
for env in ['community','community-independent']:
    sp=next((ROOT/'env'/env/'lib').glob('python*/site-packages'))
    base=sp/'pyannote/audio'
    same=0; diff=[]; extra=[]
    for f in sorted(base.rglob('*.py')):
        gp='src/pyannote/audio/'+str(f.relative_to(base))
        if gp not in blobs: extra.append(gp); continue
        (diff.append(gp) if gs(f.read_bytes())!=blobs[gp] else None) or (same:=same+1)
    missing=[p for p in blobs if p.endswith('.py') and not (base/p[len('src/pyannote/audio/'):]).exists()]
    du=(sp.glob('pyannote_audio-*.dist-info/direct_url.json'))
    print(env, 'same', same, 'diff', diff[:5], 'extra', extra[:5], 'missing', missing[:5], [p.read_text() for p in du])
