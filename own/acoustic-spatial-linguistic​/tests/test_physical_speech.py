import unittest
import numpy as np
from aslbench.common import SR
from aslbench.physical_speech import plan_cases,sources_for_case,probe_arrivals


class PhysicalReplayInvariants(unittest.TestCase):
    def test_full_grid_has_valid_support_combinations(self):
        cases=plan_cases([f'{i}.npz' for i in range(40)])
        self.assertEqual(len(cases),285)
        self.assertEqual(len({c['id'] for c in cases}),285)
        for c in cases:
            self.assertEqual(len(set(c['devices'])),c['N'])
            self.assertEqual(c['K']==1,c['SIR'] is None)
            self.assertEqual(c['K']==1,c['O']==0)

    def test_source_support_and_digital_sir_are_separate_from_acoustic_sir(self):
        case=next(c for c in plan_cases([str(i) for i in range(40)]) if c['N']==10 and c['K']==3 and c['SIR']==-5)
        rng=np.random.default_rng(37)
        cache={p:(rng.normal(size=20*SR).astype(np.float32),np.ones(20*SR,bool)) for p in case['sources']}
        waves,reference,detail=sources_for_case(case,cache)
        self.assertEqual(len({r['speaker'] for r in reference}),10)
        self.assertAlmostEqual(detail['digital_SIR_dB'],-5,places=5)
        self.assertIsNone(detail['physical_received_SIR_dB'])
        self.assertLessEqual(max(np.max(abs(x)) for x in waves),.040001)
        louder,other_reference,other_detail=sources_for_case(case,cache,speech_peak=.2)
        self.assertEqual(reference,other_reference)
        self.assertAlmostEqual(other_detail['digital_SIR_dB'],detail['digital_SIR_dB'],places=5)
        self.assertLessEqual(max(np.max(abs(x)) for x in louder),.200001)
        for first,second in zip(waves,louder):np.testing.assert_allclose(second,first*5,rtol=1e-5,atol=1e-7)

    def test_heldout_clock_fit_and_missing_code_rejection(self):
        rng=np.random.default_rng(81);template=rng.normal(size=(SR//4,4))
        observation=rng.normal(scale=.01,size=(33*SR,4))
        for t in [1.,3.,27.,29.]:
            at=round((1.0001*t+.025)*SR);observation[at:at+len(template)]+=template
        result=probe_arrivals(template,observation,.9)
        self.assertTrue(result['accepted'])
        self.assertAlmostEqual(result['clock_slope'],1.0001,places=5)
        observation[28*SR:]=rng.normal(scale=.01,size=observation[28*SR:].shape)
        self.assertFalse(probe_arrivals(template,observation,.9)['accepted'])


if __name__=='__main__':unittest.main()
