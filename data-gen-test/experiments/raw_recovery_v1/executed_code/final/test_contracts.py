import tempfile
import unittest
from pathlib import Path
import numpy as np
import soundfile as sf
from evaluate import cpwer,token_recall,diar_metrics
from spatial import calibration,delay_sum
from prepare_overlap import write_scene


class Contracts(unittest.TestCase):
    def test_extra_hypothesis_streams_are_penalized(self):
        value=cpwer({'A':'one two'},{'s1':'one two','s2':'invented words'})
        self.assertEqual(value['errors'],2)
        self.assertEqual(value['extra_stream_insertions'],2)
        self.assertEqual(cpwer({'A':'a b','B':'c d'},{'x':'c d','y':'a b'})['cpwer'],0)

    def test_target_recall_preserves_order_and_token_multiplicity(self):
        self.assertEqual(token_recall('please help me','please more words help me'),1)
        self.assertAlmostEqual(token_recall('yes yes yes','yes'),1/3)
        self.assertLess(token_recall('one two three','three two one'),1)

    def test_diarization_missing_cluster_is_not_missing_speech(self):
        truth=[dict(speaker='A',start=0.,end=1.),dict(speaker='B',start=1.,end=2.)]
        merged=[dict(speaker='one',start=0.,end=2.)]
        value=diar_metrics(truth,merged,2.)
        self.assertAlmostEqual(value['missed_speaker_seconds'],0.)
        self.assertAlmostEqual(value['confusion_speaker_seconds'],1.)
        self.assertAlmostEqual(value['der'],.5)
        extra=merged+[dict(speaker='false',start=2.,end=3.)]
        self.assertAlmostEqual(diar_metrics(truth,extra,3.)['false_alarm_speaker_seconds'],1.)

    def test_recorded_image_mixing_preserves_all_channel_samples(self):
        rng=np.random.default_rng(1);a=rng.normal(0,.1,(16000,16)).astype('float32');b=rng.normal(0,.01,a.shape).astype('float32')
        alpha=.37
        with tempfile.TemporaryDirectory() as d:
            row=write_scene(Path(d),'mix',[a,b*alpha],{})
            y,sr=sf.read(row['audio'],dtype='float32',always_2d=True)
            self.assertTrue(np.array_equal(y,(a+b*alpha)*row['common_scale']))
            self.assertEqual(sr,16000)

    def test_measured_delay_sign_reconstructs_known_shift(self):
        rng=np.random.default_rng(4);s=rng.normal(0,.1,5*16000)
        x=np.stack([s,np.r_[np.zeros(3),s[:-3]]],axis=1)
        cal=calibration(x)
        self.assertAlmostEqual(cal['delays'][1],3,delta=.1)
        y,_=delay_sum(x,cal['delays'])
        self.assertGreater(np.corrcoef(y[1000:-1000],s[1000:-1000])[0,1],.99)


if __name__=='__main__':unittest.main()
