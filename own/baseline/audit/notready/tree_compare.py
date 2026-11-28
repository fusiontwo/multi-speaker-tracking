import hashlib, sys, os, json
from pathlib import Path
a, b = Path(sys.argv[1]), Path(sys.argv[2])
def files(root):
    out = {}
    for p in root.rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts and not p.name.endswith('.pyc'):
            out[str(p.relative_to(root))] = p
    return out
fa, fb = files(a), files(b)
h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
only_a = sorted(set(fa) - set(fb)); only_b = sorted(set(fb) - set(fa))
diff = [k for k in sorted(set(fa) & set(fb)) if h(fa[k]) != h(fb[k])]
print(json.dumps(dict(a=str(a), b=str(b), n_a=len(fa), n_b=len(fb), common=len(set(fa)&set(fb)), only_a=only_a[:20], n_only_a=len(only_a),
                      only_b=only_b[:20], n_only_b=len(only_b), differing=diff[:50], n_differing=len(diff)), indent=1))
