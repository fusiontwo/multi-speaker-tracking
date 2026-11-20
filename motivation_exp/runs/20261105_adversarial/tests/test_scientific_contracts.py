import json,sys,unittest,csv
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R.parents[1]/'src'));sys.path.insert(0,str(R/'src'))
from motivation.metrics import cpwer
from motivation.real import match_words
class Contracts(unittest.TestCase):
 def test_cpwer_counts_unmatched_stream_insertions(self):
  ref=[dict(speaker='alice',start=0,text='one two')]
  hyp=[dict(speaker='x',start=0,word='one'),dict(speaker='x',start=1,word='two'),dict(speaker='y',start=0,word='extra')]
  self.assertEqual(cpwer(ref,hyp)['cpwer'],.5)
 def test_matched_word_not_duplicated_across_overlapping_refs(self):
  ref=[dict(id='a',speaker='s',start=0,end=2),dict(id='b',speaker='s',start=1,end=3)]
  got=match_words(ref,[dict(speaker='p',start=1.2,end=1.3,word='hello')],{'p':'s'})
  self.assertEqual(sum(v.count('hello') for v in got.values()),1)
 def test_no_labels_in_candidate_policy_inputs(self):
  rows=json.loads((R/'data/candidate_inputs.json').read_text());self.assertEqual(len(rows),240)
  forbidden={'reference_ids','reference','optimal_action','ground_truth','empty_matched_target','timing_miss_target','speaker_device_mapping'}
  def visit(x):
   if isinstance(x,dict):
    self.assertFalse(forbidden.intersection(x));[visit(v) for v in x.values()]
   elif isinstance(x,list):[visit(v) for v in x]
  visit(rows)
 def test_meeting_folds_disjoint(self):
  folds=json.loads((R/'results/controller_folds.json').read_text())
  self.assertEqual(len(folds),4)
  for m,f in folds.items():self.assertNotIn(m,f['train_meetings'])
 def test_no_zero_budget_recovery_or_cost(self):
  with (R/'results/control_comparison.csv').open() as f:rows=list(csv.DictReader(f))
  for r in rows:
   if float(r['extra_budget_fraction'])==0:
    for k in ['selected','cost_seconds','recovered','harmed']:self.assertEqual(float(r[k]),0)
 def test_hardware_gate_and_subset_are_separate(self):
  h=json.loads((R/'results/hardware_analysis.json').read_text());self.assertFalse(h['ten_source_gate_pass'])
  scenes=json.loads((R/'data/replay_three_v2_scenes.json').read_text());runs=json.loads((R/'results/replay_three_v2_runs.json').read_text());self.assertEqual(len(scenes),9)
  self.assertTrue(all(q['valid'] for q in runs));self.assertTrue(all(s['concurrent']<=3 for s in scenes))
  self.assertTrue(all(q['known_angles'] is False for q in scenes))
 def test_failed_alignment_does_not_become_valid_metric(self):
  self.assertFalse((R/'results/dicow_summary.json').exists())
  d=json.loads((R/'results/lexical_comparison.json').read_text())
  self.assertEqual(d['summary']['lexical_gss']['n_words'],1027);self.assertEqual(d['summary']['lexical_dicow']['n_words'],1027)
 def test_no_fabricated_measured_geometry(self):
  d=json.loads((R/'data/geometry.json').read_text());self.assertIsNone(d['microphone_coordinates'])
  for s in d['speakers']:self.assertIsNone(s['measured_acoustic_center_xyz_m'])
 def test_all_predeclared_llm_controls_completed(self):
  for folder in ['llm','llm_qwen25_3b']:
   files=[p for p in (R/'results'/folder).glob('*.json') if p.stem!='metadata'];self.assertEqual(len(files),240)
   for p in files:self.assertEqual(len(json.loads(p.read_text())['results']),5)
 def test_lexical_windows_contain_all_reference_words(self):
  scenes=json.loads((R/'data/lexical_scenes.json').read_text());self.assertEqual(sum(len(s['references']) for s in scenes),203)
  for s in scenes:
   self.assertTrue(all(u['start']>=-1e-4 and u['end']<=s['duration']+1e-4 for u in s['references']))
if __name__=='__main__':unittest.main()
