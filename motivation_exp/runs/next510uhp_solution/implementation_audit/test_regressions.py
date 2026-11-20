"""Silent regression tests for bugs found in the implementation audit."""
import sys
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT.parent/'longform_10speaker_array/src'))
from analyze_usb_trace import trace_address_mapping
from usb_dynamic_stream_scheduler import Scheduler,Event

class AuditRegressions(unittest.TestCase):
    def test_trace_does_not_read_current_card_numbers(self):
        devices=[dict(properties={'alsa.card':'999','device.bus_path':'pci-0000:0a:00.0-usb-0:4.4.3.1.1.2:1.0'})]
        meta={'devices':[{'bus':1,'address':42,'path':'1-4.4.3.1.1.2'}]}
        with patch.object(Path,'resolve',side_effect=AssertionError('No live sysfs allowed')):
            self.assertEqual(trace_address_mapping(devices,meta),{(1,42):0})

    def test_trace_requires_unambiguous_saved_address(self):
        devices=[dict(properties={'device.bus_path':'pci-0000:0a:00.0-usb-0:4.4:1.0'})]
        meta={'devices':[{'bus':1,'address':42,'path':'1-4.4'},{'bus':2,'address':5,'path':'2-4.4'}]}
        with self.assertRaises(ValueError):trace_address_mapping(devices,meta)

    def reject(self,event):
        s=Scheduler([{'properties':{'alsa.card':'0'}}],{0:'group'},{},diagnostic=True)
        with patch('usb_dynamic_stream_scheduler.PCM',side_effect=AssertionError('Must reject before hardware access')) as pcm:
            with self.assertRaises(ValueError):s.play([event])
            pcm.assert_not_called()

    def test_wrong_rate_rejected_before_pcm(self):
        self.reject(Event('wrong_rate','s',0,0,np.zeros(16000),sample_rate=16000))

    def test_stereo_source_rejected_before_pcm(self):
        self.reject(Event('stereo','s',0,0,np.zeros((100,2))))

    def test_nonfinite_source_rejected_before_pcm(self):
        self.reject(Event('nan','s',0,0,np.array([np.nan])))

    def test_invalid_device_rejected_before_pcm(self):
        self.reject(Event('device','s',1,0,np.zeros(100)))

    def test_invalid_timeline_rejected_before_pcm(self):
        self.reject(Event('time','s',0,-1,np.zeros(100)))

if __name__=='__main__':unittest.main()
