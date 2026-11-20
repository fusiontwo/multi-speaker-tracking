import copy
import unittest
import numpy as np
from aslbench.neural_channel_extension import align_masks,mask_mvdr
from aslbench.common_backbone import masked_input,units_for_window
from aslbench.heldout_calibration import detection
from aslbench.confidence_extension import gated_words,reliability
from aslbench.extension_report import ci,paired


class ExtensionControls(unittest.TestCase):
    def test_mask_labels_are_aligned_without_reference_audio(self):
        ref=np.random.default_rng(32).uniform(size=(10,12,3)).astype(np.float32)
        np.testing.assert_array_equal(align_masks(ref,ref[:,:,[2,0,1]]),ref)

    def test_duplicate_channels_do_not_add_information_or_break_mvdr(self):
        rng=np.random.default_rng(9);z=(rng.normal(size=(8,40,1))+1j*rng.normal(size=(8,40,1))).astype(np.complex64)
        masks=rng.uniform(size=(8,40,3)).astype(np.float32)
        a=mask_mvdr(np.repeat(z,2,axis=2),masks);b=mask_mvdr(np.repeat(z,16,axis=2),masks)
        self.assertTrue(np.isfinite(b).all());np.testing.assert_allclose(a,b,rtol=2e-4,atol=2e-4)

    def test_withheld_modalities_cannot_leak_through_predictor_input(self):
        x=np.random.default_rng(1).normal(size=(30,5)).astype(np.float32);y=x.copy();y[:,[0,2]]+=1000
        np.testing.assert_array_equal(masked_input(x,np.array([0,1,0])),masked_input(y,np.array([0,1,0])))

    def test_asr_unit_segmentation_does_not_use_reference_speaker_labels(self):
        hyp={'asr':{'segments':[dict(start=0,end=3)],'words':[dict(start=0,end=1,word='one',speaker='A'),dict(start=2,end=3,word='two',speaker='B')]}}
        a=units_for_window(hyp,0,3);other=copy.deepcopy(hyp)
        for w in other['asr']['words']:w['speaker']='unrelated label'
        self.assertEqual(a,units_for_window(other,0,3));self.assertEqual(len(a[0]),2)

    def test_frozen_threshold_ties_are_negative_and_test_rate_not_forced(self):
        r=detection([.2,.7,.5,.8],[1,1,0,0],.5)
        self.assertEqual(r['false_positive'],1);self.assertEqual(r['true_positive'],1)

    def test_confidence_gate_preserves_words_and_rejects_high_confidence_changes(self):
        before=[dict(start=0,end=1,word='hello',speaker='A'),dict(start=3,end=4,word='again',speaker='B')]
        after=[dict(w,speaker='C') for w in before]
        result=gated_words(before,after,np.array([.1,.9]),.5)
        self.assertEqual([w['speaker'] for w in result],['C','B'])
        self.assertEqual(before[0]['speaker'],'A')
        bad=copy.deepcopy(after);bad[0]['word']='invented'
        with self.assertRaises(ValueError):gated_words(before,bad,np.array([.1,.9]),.5)
        self.assertIsNone(reliability([],[])['ece10'])

    def test_statistics_weight_meetings_equally_and_match_conditions(self):
        value=ci([0]*20+[1],['one meeting']*20+['second meeting'])
        self.assertEqual(value['mean'],.5);self.assertEqual(value['clusters'],2)
        rows=[dict(case='x',meeting='m1',condition='a',cpwer=.2),dict(case='x',meeting='m1',condition='b',cpwer=.3),dict(case='unpaired',meeting='m2',condition='b',cpwer=100)]
        contrast=paired(rows,'a','b')
        self.assertAlmostEqual(contrast['mean'],.1);self.assertEqual(contrast['paired_cases'],1)


if __name__=='__main__':unittest.main()
