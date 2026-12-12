import sys,unittest
from pathlib import Path
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base/"src"))
from model import parse,Model

class TestLanguage(unittest.TestCase):
    def test_exact_response(self):
        for raw,status in [(" A\n","ok"),("Z","invalid_id"),("Speaker A","invalid_format"),("","invalid_format")]:
            self.assertEqual(parse(raw,{"A":[]})[1],status)
    def test_labels_only_from_enrollment(self):
        profile,_=Model.__new__(Model).enroll([{"speaker":"C","text":"We need more time."}])
        self.assertEqual(profile,{"C":["We need more time."]})
