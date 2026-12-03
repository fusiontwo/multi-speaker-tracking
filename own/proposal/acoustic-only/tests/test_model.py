import sys,tempfile,unittest
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base/"src"))
from audio import read
from model import Model

class TestVoice(unittest.TestCase):
    def test_oracle_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"ch0.wav"
            sf.write(path,np.arange(100)/128,16000,subtype="FLOAT")
            wave=read(path,{"start_time":"0.0001","end_time":"0.0011"},16000)
            np.testing.assert_array_equal(wave,np.arange(2,17)/128)
    def test_cosine(self):
        model=Model.__new__(Model)
        model.embedding=lambda r:torch.tensor([1.,0.])
        label,status,d=model.predict({},{"A":torch.tensor([0.,9.]),"B":torch.tensor([2.,0.])})
        self.assertEqual((label,status),("B","ok"));self.assertEqual(d["cosine_similarity"]["B"],1)
