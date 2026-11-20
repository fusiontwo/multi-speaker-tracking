import unittest
import numpy as np
from aslbench.localization import srp_phat, circular_error, track_angles


class LocalizationPhysics(unittest.TestCase):
    def test_delayed_plane_wave_has_correct_direction(self):
        angles=np.arange(8)*np.pi/4
        positions=np.column_stack([.03*np.cos(angles),.03*np.sin(angles),np.zeros(8)])
        rng=np.random.default_rng(4);n=16000;source=rng.normal(size=n)
        frequency=np.fft.rfftfreq(n,1/16000);spectrum=np.fft.rfft(source)
        for azimuth in [0,62,180,274]:
            direction=np.array([np.cos(np.deg2rad(azimuth)),np.sin(np.deg2rad(azimuth)),0])
            delay=-positions@direction/343
            x=np.fft.irfft(spectrum[:,None]*np.exp(-2j*np.pi*frequency[:,None]*delay),n=n,axis=0)
            result=srp_phat(x,positions)
            self.assertLessEqual(np.max(circular_error(result['azimuth'],azimuth)),2)

    def test_circular_tracker_crosses_zero_without_180_degree_jump(self):
        track=track_angles([358,0,2,4])
        self.assertLess(np.max(circular_error(track[1:],track[:-1])),5)


if __name__=='__main__':unittest.main()
