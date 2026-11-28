"""Re-hash LS-EEND logits: unmodified abb1e53 scratch run vs stored scored runs A and B; report inode/link/mtime separation."""
import hashlib, os, sys, json
from pathlib import Path
S = Path('/tmp/claude-1000/-home-yereum-proj-multi-speaker-own-baseline/e73bd070-ac96-4405-9d8b-7a8e15bc06fd/scratchpad/lseend/unmod_full')
O = Path('/home/yereum/speech-official-XyMSS1/outputs')
sub = 'outputs/data/onl_allspk_version_10w_ver_204_ch_ver_88/preds'
def h(p): return hashlib.sha256(p.read_bytes()).hexdigest()
res = {}
for split, a, b in [('test','lseend-native-test','lseend-native-independent-test'),('dev','lseend-native-dev','lseend-native-independent-dev')]:
    un = sorted((S/split/'run'/sub).glob('*.npy'))
    A = {p.stem: p for p in (O/a/sub).glob('*.npy')}
    B = {p.stem: p for p in (O/b/sub).glob('*.npy')}
    same_all = True; rows = []
    for p in un:
        ha, hb, hu = h(A[p.stem]), h(B[p.stem]), h(p)
        sa, sb = A[p.stem].stat(), B[p.stem].stat()
        rows.append((p.stem, hu == ha, hu == hb, sa.st_ino != sb.st_ino, sa.st_nlink, sb.st_nlink))
        same_all &= (hu == ha == hb)
    mt = lambda d: sorted(x.stat().st_mtime for x in (O/d/sub).glob('*.npy'))
    import datetime
    f = lambda t: datetime.datetime.fromtimestamp(t).strftime('%m-%d %H:%M')
    print(split, 'unmod files', len(un), 'A', len(A), 'B', len(B), 'all three equal', same_all,
          'distinct inodes A/B', all(r[3] for r in rows), 'max nlink', max(max(r[4], r[5]) for r in rows),
          'A mtime', f(mt(a)[0]), '-', f(mt(a)[-1]), 'B mtime', f(mt(b)[0]), '-', f(mt(b)[-1]),
          'unmod mtime', f(min(p.stat().st_mtime for p in un)), '-', f(max(p.stat().st_mtime for p in un)))
    print('  unmod not equal:', [r[0] for r in rows if not (r[1] and r[2])])
