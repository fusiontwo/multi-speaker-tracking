"""Project space for preserved ArrayDPS waveforms using verified completed trial archives and roster lengths."""
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import time
import zipfile

import numpy as np

base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base/'recipes'))
from arraydps_spatial_benchmark import ROOT, TABLES, restored_roster


def main():
    audit_path=base/'evidence/inputs/arraydps-resume-environment-audit.json'
    audit=json.loads(audit_path.read_bytes())
    frames={s:sum(row['files']['mix']['frames'] for row in restored_roster(s)) for s in (2,3)}
    results={}
    pilots={}
    for table,(speakers,channels) in TABLES.items():
        observed=0
        payload=0
        count=0
        for role in ('primary','independent'):
            name=f'arraydps-table{table}-{role}'
            folder=ROOT/'outputs'/name
            for rel,expected in audit['checks'].get(name,{}).get('receipts',{}).items():
                receipt=folder/rel
                raw=receipt.read_bytes()
                assert hashlib.sha256(raw).hexdigest()==expected
                trial=json.loads(raw)
                path=receipt.with_name('reference_channel.npz')
                with np.load(path,allow_pickle=False) as pack:
                    x=pack['estimates']
                assert x.dtype==np.float32 and x.shape==(speakers,trial['frames'])
                assert hashlib.sha256(x.tobytes()).hexdigest()==trial['estimates_sha256']
                payload+=x.nbytes
                observed+=path.stat().st_size
                count+=1
                if table in (2,7) and table not in pilots:
                    with zipfile.ZipFile(path) as src:
                        entry=src.read('estimates.npy')
                    out=io.BytesIO()
                    started=time.monotonic()
                    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_LZMA) as z:
                        z.writestr('estimates.npy',entry)
                    seconds=time.monotonic()-started
                    out.seek(0)
                    with np.load(out,allow_pickle=False) as z:
                        decoded=z['estimates']
                    assert decoded.dtype==x.dtype and decoded.shape==x.shape and decoded.tobytes()==x.tobytes()
                    pilots[table]=dict(path=rel,environment=role,current_npz_bytes=path.stat().st_size,
                                       lzma_npz_bytes=out.getbuffer().nbytes,lzma_encoding_seconds=seconds,
                                       samples=x.size,pcm_sha256=trial['estimates_sha256'])
        total=frames[speakers]*speakers*4*5*2
        results[table]=dict(trials=count,observed_npz_bytes=observed,observed_float32_bytes=payload,
                            full_two_environment_float32_bytes=total,observed_ratio=observed/payload,
                            projected_remaining_npz_bytes=int((total-payload)*observed/payload))
    assert sum(x['trials'] for x in results.values())==audit['completed_trials']
    result=dict(audit_sha256=hashlib.sha256(audit_path.read_bytes()).hexdigest(),tables=results,lossless_codec_pilots=pilots,
                projected_remaining_npz_bytes=sum(x['projected_remaining_npz_bytes'] for x in results.values()),
                free_filesystem_bytes=shutil.disk_usage(ROOT/'outputs').free,
                scope='Full two-installation Tables 2/4/5/7, five trials; remaining waveform space extrapolated at each table’s observed compression ratio. Excludes logs, inputs, score files and contention with other jobs. LZMA was tested in memory only.')
    (base/'evidence/inputs/arraydps-residual-storage-projection.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result['projected_remaining_npz_bytes'],result['free_filesystem_bytes'],pilots)


if __name__=='__main__':
    main()
