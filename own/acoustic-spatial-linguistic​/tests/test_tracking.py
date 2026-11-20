import unittest
import numpy as np
from aslbench.multisource_tracking import render_source,spatial_spectrum,angle_tracks,localization_metrics,beamform_track
from aslbench.localization import circular_error


class TrackingInvariants(unittest.TestCase):
    def test_generated_delay_and_blind_azimuth(self):
        positions=np.array([[x,y,0] for x in [-.063,-.021,.021,.063] for y in [-.063,-.021,.021,.063]])
        dry=np.random.default_rng(9).normal(size=16000).astype(np.float32)
        for angle in [30,140,260]:
            x=render_source(dry,np.full(10,angle),2.,positions,reflection=0)
            score=spatial_spectrum(x,positions);estimate=score['azimuth'][np.argmax(score['scores'],1)]
            self.assertLess(float(np.median(circular_error(estimate,angle))),3.)
            correct=beamform_track(x,positions,np.full(10,angle))
            wrong=beamform_track(x,positions,np.full(10,(angle+90)%360))
            self.assertGreater(np.mean(correct**2),np.mean(wrong**2))

    def test_velocity_tracks_cross_without_reference_ids(self):
        observations=[[40+2*i,100-2*i] for i in range(15)]
        observations += [[100-2*i,40+2*i] for i in range(15,30)]
        tracks=angle_tracks(observations)
        self.assertEqual(len(tracks),2)
        self.assertAlmostEqual(tracks['track_0'][-1],98.)
        self.assertAlmostEqual(tracks['track_1'][-1],42.)

    def test_one_prediction_cannot_localize_two_references(self):
        ref=[dict(speaker=str(i),start=0,end=1) for i in range(2)]
        hyp=[dict(speaker='x',channel=0,start=0,end=1)]
        truth=np.zeros((2,10));prediction={'0':np.zeros(10)}
        result=localization_metrics(ref,hyp,truth,prediction,1.,{'x':'0'})
        self.assertEqual(result['recall20'],.5)
        self.assertEqual(result['identity_localization_recall20'],.5)

    def test_silence_false_localizations_count(self):
        hyp=[dict(speaker='x',channel=0,start=0,end=1)]
        result=localization_metrics([],hyp,np.zeros((1,10)),{'0':np.zeros(10)},1.)
        self.assertEqual(result['false_localizations'],10)
        self.assertIsNone(result['recall20'])


if __name__=='__main__':unittest.main()
