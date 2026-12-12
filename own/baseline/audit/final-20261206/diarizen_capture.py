"""Store already committed native NPY capture bytes by reference instead of duplicating them on resume."""
import io
import os
from pathlib import Path
import runpy
import sys
import numpy as np

def main():
    worker,reg,uid,side,attempt=sys.argv[1:]
    dest=Path(attempt)
    save=np.save
    def capture(file,array,*args,**kwargs):
        if not isinstance(file,(str,os.PathLike)) or Path(file).parent!=dest:
            return save(file,array,*args,**kwargs)
        path=Path(file)
        if path.name.startswith('powerset-'):
            originals=[dest.parent/'batch-cache'/path.name.replace('powerset-','seg-',1)]
        elif path.name in ('hard_activity.npy','filtered_activity.npy'):
            originals=[p for p in sorted(dest.parent.glob('attempt-*/'+path.name)) if p.parent!=dest]
        else:
            return save(file,array,*args,**kwargs)
        existing=[p for p in originals if p.is_file()]
        if not existing:return save(file,array,*args,**kwargs)
        buf=io.BytesIO()
        save(buf,array,*args,**kwargs)
        total=buf.tell()
        for p in existing:
            if p.stat().st_size!=total:continue
            buf.seek(0)
            with p.open('rb') as f:
                if any(chunk!=buf.read(len(chunk)) for chunk in iter(lambda:f.read(2**20),b'')):continue
            if path.exists() or path.is_symlink():raise FileExistsError(path)
            path.symlink_to(p.absolute())
            return
        return save(file,array,*args,**kwargs)
    np.save=capture
    sys.argv=[worker,reg,uid,side,attempt]
    sys.path.insert(0,str(Path(worker).resolve().parent))
    runpy.run_path(worker,run_name='__main__')
if __name__=='__main__':main()
