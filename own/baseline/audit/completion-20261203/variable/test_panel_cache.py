"""Check precision-arm interruption and source identity with a retained native waveform."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import gpu_factorial as f
from full_precision import matched_metrics,SIGNAL_FIELDS,precision_plan


class AllocationLimit(Exception):
    pass


class PanelCacheTest(unittest.TestCase):
    def setUp(self):
        scratch=tempfile.TemporaryDirectory(dir='/dev/shm')
        self.addCleanup(scratch.cleanup)
        self.dir=Path(scratch.name)
        self.ids=[f'{k:06d}' for k in range(8)]
        self.arm='9ch_unmatch-0-fp32-b1'
        self.binding=dict(precision='fp32',batch_size=1,ids=self.ids)
        self.calls=[]
        self.interrupt_at=None
        p=f.CPU_B/'9ch_unmatch'/'000000.npy'
        native=np.load(p,allow_pickle=False)
        self.assertEqual(f.score.digest(native.tobytes()),f.read(p.with_suffix('.json'))['wave_sha256'])
        self.wave=native[:64].copy()

    def measure(self,start,ids):
        self.calls.append(start)
        rows={}
        for pos,uid in enumerate(ids):
            wave=self.wave+int(uid)
            with f.atomic(self.dir/(self.arm+'-'+uid+'.npy')) as stream:
                np.save(stream,wave,allow_pickle=False)
            if (start,pos)==self.interrupt_at:
                raise InterruptedError('between native waveform and measurement commit')
            rows[uid]=dict(wave_sha256=f.score.digest(wave.tobytes()),score=float(pos))
        return rows,12.

    def run_arm(self,size=1,measure=None):
        return f.run_batches(self.dir,self.arm,self.binding,self.ids,size,measure or self.measure,AllocationLimit)

    def test_singleton_resume(self):
        self.interrupt_at=(3,0)
        with self.assertRaises(InterruptedError):
            self.run_arm()
        self.assertFalse((self.dir/(self.arm+'.json')).is_file())
        self.calls.clear()
        self.interrupt_at=None
        out=self.run_arm()
        self.assertEqual(self.calls,list(range(3,8)))
        self.assertEqual(list(out['scenes']),self.ids)
        self.calls.clear()
        self.assertEqual(self.run_arm(),out)
        self.assertFalse(self.calls)

    def test_partial_batch_eight(self):
        self.binding['batch_size']=8
        self.arm='9ch_unmatch-0-fp32-b8'
        self.interrupt_at=(0,4)
        with self.assertRaises(InterruptedError):
            self.run_arm(8)
        self.assertFalse(any(self.dir.glob('*.json')))
        self.interrupt_at=None
        self.assertEqual(len(self.run_arm(8)['scenes']),8)
        self.assertEqual(self.calls,[0,0])

    def test_changed_arm(self):
        self.run_arm()
        self.binding['precision']='amp'
        with self.assertRaises(ValueError):
            self.run_arm()

    def test_damaged_metric(self):
        self.run_arm()
        p=self.dir/(self.arm+'.json')
        data=json.loads(p.read_bytes())
        data['scenes'][self.ids[3]]['score']=float(33)
        f.write_json(p,data)
        with self.assertRaises(ValueError):
            self.run_arm()

    def test_damaged_wave(self):
        self.run_arm()
        p=self.dir/(self.arm+'-'+self.ids[0]+'.npy')
        np.save(p,self.wave+1)
        with self.assertRaises(ValueError):
            self.run_arm()

    def test_allocator_limit(self):
        def cap(start,ids):
            if start==2:
                raise AllocationLimit()
            return self.measure(start,ids)
        out=self.run_arm(measure=cap)
        self.assertEqual(out['status'],'CUDA memory cap reached')
        self.assertEqual(list(out['scenes']),self.ids[:2])
        self.assertEqual(self.run_arm(),out)

    def test_signed_lag_cancellation(self):
        self.assertEqual(f.signed_lags(dict(lag=[-1,1],native_lag=[-1,1])),[-1,1])
        with self.assertRaises(ValueError):
            f.signed_lags(dict(lag=[-1,1],native_lag=[1,-1]))

class PrecisionAdmissionTest(unittest.TestCase):
    def test_full_roster_and_tf32_controls(self):
        panel={i:dict(archived_amp_reproduced=True,scorers_agree=True,complete=True,
                      comparisons={'native-amp-b8/amp-b8':{'waveforms_changed':0}}) for i in range(4)}
        self.assertEqual(precision_plan(panel),(8,['fp32']))
        panel[2]['comparisons']['native-amp-b8/amp-b8']['waveforms_changed']=1
        self.assertEqual(precision_plan(panel),(8,['fp32','amp']))
        panel[2]['complete']=False
        self.assertEqual(precision_plan(panel),(1,['fp32','amp']))
        panel[1]['scorers_agree']=False
        with self.assertRaises(ValueError):
            precision_plan(panel)

class SignalRowsTest(unittest.TestCase):
    def test_full_archived_rosters(self):
        for side in ('eval-A','eval-B'):
            for mics in (9,10):
                path=f.score.OLD/side/'per_scene/seg_2s'/f'{mics}ch_unmatch'/f'spatex_variable_budget{mics}'/'per_sample.csv'
                with path.open() as stream:
                    rows=list(csv.DictReader(stream))
                self.assertEqual([v['sample_id'] for v in rows],[f'{i:06d}' for i in range(500)])
                for row in rows:
                    self.assertEqual(*matched_metrics(row,row,mics))

    def test_reject_partial_or_nonfinite(self):
        row={k:1. for k in SIGNAL_FIELDS}
        row['n_valid_mics']=9
        partial=dict(row)
        del partial['pesq_nb']
        for bad in (partial,dict(row,stoi=''),dict(row,stoi=float('nan')),dict(row,n_valid_mics=8)):
            for left,right in ((bad,row),(row,bad)):
                with self.assertRaises(ValueError):
                    matched_metrics(left,right,9)

if __name__=='__main__':
    unittest.main(verbosity=2)
