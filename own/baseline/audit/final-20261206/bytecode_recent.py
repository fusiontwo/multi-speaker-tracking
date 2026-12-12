"""Preserve regenerated, source-backed Nemotron interpreter caches using the repository's bytecode packer."""
import json,os,shutil,subprocess,sys,time
from pathlib import Path
d=Path(__file__).resolve().parent
root=(d.parents[1]/'.artifacts').resolve()
if __name__=='__main__':
    template=(root/'tools/archive_bytecode.py').read_text()
    for name in ('nemotron-official-cu12','nemotron-official-cu13'):
        env=root/'env'/name
        dest=root/'staging/build-cache-20261206'/('regenerated-'+name+'.tar.zst')
        if len(sys.argv)>1 and sys.argv[1]=='restore':
            if dest.exists():subprocess.run(['tar','--zstd','--skip-old-files','-xf',dest,'-C',env],check=True)
            continue
        if dest.exists():continue
        generated=[p for p in env.rglob('*.pyc') if p.parent.name=='__pycache__' and not p.is_symlink()]
        reserve=sum(p.stat().st_size for p in generated)
        if shutil.disk_usage(d).free-reserve<43_505_000_000:continue
        code=template.replace("root=Path(__file__).resolve().parents[1]",'root=Path('+repr(str(root))+')')
        code=code.replace("env=root/'env'",'env=Path('+repr(str(env))+')')
        code=code.replace("archive=root/'staging/env-bytecode-20261126T0316.tar.zst'",'archive=Path('+repr(str(dest))+')')
        done=subprocess.run([sys.executable,'-IB','-c',code],capture_output=True,text=True,check=True)
        info=next(row for row in done.stdout.splitlines() if row.startswith('Archive verified')).split()
        with (d/'bytecode-recent.jsonl').open('a') as f:
            print(json.dumps(dict(time=time.time(),env=name,files=int(info[2]),allocated=int(info[3]),archived=int(info[4]),archive=str(dest))),file=f)
