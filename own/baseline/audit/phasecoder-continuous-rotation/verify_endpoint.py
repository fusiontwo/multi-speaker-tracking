"""Verify saved per-example endpoints and collect observed resource peaks on CPU."""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent


def read(name):
    return json.loads((OUT/name).read_text())


def main():
    record, inputs, status = (read(name) for name in ('result.json','cpu-equivalence.json','status.json'))
    assert inputs['passed'] and record['complete'] and record['backend']=='gpu'
    assert record['batch']==128 and record['step']==48000 and status['exit_code']==0 and status['lease_seconds']<=1200
    assert [row['step'] for row in record['history']]==list(range(0,48001,1000))
    with (OUT/record['checkpoint']).open('rb') as fp:
        assert hashlib.file_digest(fp,'sha256').hexdigest()==record['checkpoint_sha256']
    with np.load(OUT/record['checkpoint'],allow_pickle=False) as st:
        names=st['__names__']
        h=hashlib.sha256()
        for i,name in enumerate(names):
            v = st[f'{i:04d}']
            assert np.isfinite(v).all()
            h.update(name.encode())
            h.update(np.ascontiguousarray(v))
        assert h.hexdigest()==record['params_digest']
    grid=np.arange(-180.,181.,10.)
    final=record['history'][-1]
    first=record['history'][0]
    with np.load(OUT/'predictions.npz',allow_pickle=False) as z:
        truth=z['truth_az']
        assert truth.shape==(512,) and hashlib.sha256(truth.tobytes()).hexdigest()==inputs['original_random_arrays'][4]
        orders=z['coordinate_order']
        assert np.all(np.sort(orders,axis=1)==np.arange(4)) and np.all(orders!=np.arange(4))
        assert hashlib.sha256(orders.tobytes()).hexdigest()==inputs['test_geometry_order']
        assert np.allclose(np.linalg.norm(z['circle_mics'],axis=2),.045,rtol=0,atol=1e-15)
        assert not z['circle_mics'][:,:,2].any()
        assert len(np.unique(z['circle_mics'][:,0,0]))==512
        for key in ('circle_correct','circle_deranged','arbitrary_correct','arbitrary_deranged'):
            forced, full=z[key].T
            em=full!=37
            assert len(full)==len(forced)==512 and np.all((0<=forced)&(forced<37))
            assert np.array_equal(full[em],forced[em])
            err=np.abs((grid[forced]-truth+180)%360-180)
            hit=err<=10
            a=final[key]
            assert (len(truth),int(hit.sum()),int(em.sum()),int((~em).sum()),int((hit&em).sum()))==(
                   a['n'],a['hits10'],a['emitted'],a['abstained'],a['full_hits10'])
            for observed,expected in [(a['mae'],err.mean()),(a['acc10'],hit.mean()*100),
                                      (a['full_acc10'],(hit&em).mean()*100)]:
                assert math.isclose(observed,expected,abs_tol=1e-10)
            if em.any():
                assert math.isclose(a['emitted_mae'],err[em].mean(),abs_tol=1e-10)
            else:
                assert a['emitted_mae'] is None
    k4dir=OUT.parents[1]/'.artifacts/outputs/phasecoder-1p5m-retrain-20261202/gates'
    k4=json.loads((k4dir/'gate3-exposure-k4.json').read_text())['runs']['rotation-exposure-K4']['history']
    for k in ('acc10','mae'):
        assert math.isclose(k4[0][k],first['arbitrary_correct'][k],abs_tol=1e-10)
    with (OUT/'telemetry.csv').open() as fp:
        telemetry=list(csv.DictReader(fp))
    def values(key):
        return [float(r[key]) for r in telemetry if r[key] not in ('','[N/A]','N/A')]
    gaps={k:final[left]['acc10']-final[right]['acc10'] for k,left,right in [
        ('circle_minus_arbitrary_pp','circle_correct','arbitrary_correct'),
        ('circle_geometry_drop_pp','circle_correct','circle_deranged'),
        ('arbitrary_geometry_drop_pp','arbitrary_correct','arbitrary_deranged')]}
    summary=dict(forced_acc10_gaps=gaps,verified=True,training_examples=record['batch']*record['step'],
        checkpoint_bytes=(OUT/record['checkpoint']).stat().st_size,checkpoint_sha256=record['checkpoint_sha256'],
        telemetry_samples=len(telemetry),queue_seconds=status['queue_seconds'],lease_seconds=status['lease_seconds'],
        gpu_device_peak_used_mib=max(values('used_mib')),process_peak_gpu_mib=max(values('process_gpu_mib')),
        sampled_peak_rss_kib=max(values('peak_rss_kib')),minimum_host_available_kib=min(values('host_available_kib')),
        sampled_mean_gpu_util_pct=sum(values('util_pct'))/len(values('util_pct')),peak_gpu_temp_c=max(values('temp_c')),
        minimum_free_disk_bytes=min(values('disk_free_bytes')),k4_step0_arbitrary_matches=True)
    (OUT/'verified.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
