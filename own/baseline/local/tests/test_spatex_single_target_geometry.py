"""Exercise the repaired renderer through the single-target trainer's imported Dataset class."""
import importlib.util
import math
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
FOLDER=ROOT/'audit/completion-20261203/spatex/single'
sys.path.insert(0,str(FOLDER))
from training_route import DATA, UPSTREAM, prepare

class SingleTargetGeometryTest(unittest.TestCase):
    def test_wall_limited_direction_through_trainer(self):
        import numpy as np
        import pyroomacoustics as pra
        code=prepare()
        sys.path.insert(0,str(code))
        from src.training import train, dataset
        self.assertIs(train.Dataset,dataset.LibriSpeechTSEDataset)
        self.assertEqual(Path(dataset.__file__).resolve(),code/DATA)
        original_spec=importlib.util.spec_from_file_location('original_single_target',UPSTREAM/DATA)
        original=importlib.util.module_from_spec(original_spec)
        original_spec.loader.exec_module(original)
        def render(module):
            locations=[]
            native=pra.ShoeBox.add_source
            def receive(room,p,*args,**kwargs):
                locations.append(p)
                return native(room,p,*args,**kwargs)
            with patch.object(pra.ShoeBox,'add_source',receive):
                images=module._generate_room_rirs([28,90],n_mics=4,room_dim=[5,4,3],source_distance=3,rt60=.18)
            self.assertTrue(all(x.shape[0]==4 and np.isfinite(x).all() for x in images))
            return [math.degrees(math.atan2(x-2.5,y-2))%360 for x,y,_ in locations]
        before,after=render(original),render(dataset)
        self.assertGreater(abs(before[0]-28),1)
        self.assertAlmostEqual(after[0],28,places=9)
        self.assertAlmostEqual(before[1],after[1],places=9)

if __name__=='__main__':
    unittest.main()
