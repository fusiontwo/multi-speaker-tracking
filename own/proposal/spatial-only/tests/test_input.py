import csv,sys,tempfile,unittest
from pathlib import Path
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base/"src"))
import model
from run import load,KEY
class TestInput(unittest.TestCase):
    def test_evaluation_rejects_truth(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"bad.csv"
            fields=KEY+list(model.INPUTS|getattr(model,"EVAL_EXTRA",set()))+["speaker"]
            with path.open("w") as f: csv.writer(f).writerow(fields)
            with self.assertRaises(ValueError): load(path,model.INPUTS|getattr(model,"EVAL_EXTRA",set()))
