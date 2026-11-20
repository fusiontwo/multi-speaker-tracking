import copy
import unittest
from aslbench.wolf_reference_review import validate_records


class IndependentReferenceContract(unittest.TestCase):
    def setUp(self):
        self.meta=dict(candidate_ids=['0'],sessions={'s':dict(duration=2.,headsets=['A'])})
        self.candidate=dict(candidate_id='0',session='s',headset='A',keep='yes',reviewer='test reviewer',verified_start='0.1',verified_end='1.1',verified_speaker='A',verified_text='synthetic fixture')
        self.coverage=dict(session='s',headset='A',start='0',end='2',complete_interval_reviewed='yes',missed_utterances_added='yes',crosstalk_checked='yes',reviewer='test reviewer',reviewed_at='test fixture')

    def test_blank_candidate_is_never_confirmation(self):
        candidate=dict(self.candidate,keep='',verified_text='')
        errors,_=validate_records(self.meta,[candidate],[self.coverage],[])
        self.assertTrue(errors)

    def test_uninspected_gaps_reject_otherwise_correct_candidates(self):
        for field,value in [('end','1.5'),('missed_utterances_added',''),('crosstalk_checked','')]:
            coverage=dict(self.coverage,**{field:value})
            self.assertTrue(validate_records(self.meta,[self.candidate],[coverage],[])[0])

    def test_missing_duplicate_and_out_of_range_rejected(self):
        for candidates in [[],[self.candidate,self.candidate],[dict(self.candidate,verified_end='3')],[dict(self.candidate,verified_start='nan')]]:
            self.assertTrue(validate_records(self.meta,candidates,[self.coverage],[])[0])

    def test_rejected_candidate_and_manually_added_omission(self):
        candidate=dict(self.candidate,keep='no')
        addition=copy.deepcopy(self.candidate);addition.pop('candidate_id');addition.pop('keep')
        errors,segments=validate_records(self.meta,[candidate],[self.coverage],[addition])
        self.assertEqual(errors,[])
        self.assertEqual(len(segments['s']),1)
        self.assertNotIn('words',segments['s'][0])


if __name__=='__main__':unittest.main()
