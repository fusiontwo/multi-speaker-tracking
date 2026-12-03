import json
import sys
import unittest
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(base/"src"),str(base/"configs")]
from model import Model, angular, circular
from official_array import multichannel_mic_pos_xyz_cm

class TestSpatial(unittest.TestCase):
    def setUp(self):
        self.net=Model(json.loads((base/"configs/model.json").read_text()),base,base)
    def test_published_channel_coordinates(self):
        np.testing.assert_allclose(self.net.xy,multichannel_mic_pos_xyz_cm()[:,:2]/100,atol=1e-12)
    def test_plane_wave_direction_and_wrap(self):
        self.assertEqual(angular(359,1),2)
        self.assertLess(angular(circular([357,0,3])[0],0),1e-8)
        rng=np.random.default_rng(123)
        freq=np.fft.rfftfreq(16000,1/16000)
        spectrum=np.fft.rfft(rng.normal(size=16000))
        theta=np.deg2rad(318)
        dt=self.net.xy@np.array([np.cos(theta),np.sin(theta)])/343
        wave=np.fft.irfft(spectrum[:,None]*np.exp(2j*np.pi*freq[:,None]*dt),axis=0)
        self.assertLessEqual(angular(self.net.estimate(wave.astype("float32")),318),1)
