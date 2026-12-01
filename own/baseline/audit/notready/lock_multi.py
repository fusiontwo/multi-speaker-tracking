import sys, tomllib, re, json
from importlib import metadata
norm=lambda n: re.sub(r'[-_.]+','-',n).lower()
lock=tomllib.loads(open(sys.argv[1],'rb').read().decode()); extra=sys.argv[2]
pk={}
for p in lock['package']: pk.setdefault(norm(p['name']),[]).append(p)
inst={norm(d.metadata['Name']):d.version for d in metadata.distributions()}
for n,v in sorted(inst.items()):
    c=pk.get(n,[])
    vs=sorted({x.get('version','dyn') for x in c})
    if len(vs)>1:
        m=[x for x in c if x.get('version')==v]
        mk=' '.join(m[0].get('resolution-markers',[])) if m else ''
        has_self=f"extra == 'extra-12-nemo-toolkit-{extra}'" in mk
        has_other=f"extra == 'extra-12-nemo-toolkit-{ {'cu13':'cu12','cu12':'cu13'}[extra] }'" in mk
        print(f"{n:28s} inst={v:22s} lock={vs} self_marker={has_self} other_marker={has_other} nmarkers={len(m[0].get('resolution-markers',[])) if m else 0}")
