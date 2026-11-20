import unittest
from aslbench.real_error_experiment import localized_assignments


class EventMatching(unittest.TestCase):
    def test_overlapping_omissions_are_not_lost_to_greedy_assignment(self):
        truth=[dict(type='missing_utterance',start=0,end=2),dict(type='missing_utterance',start=1,end=3)]
        issues=[dict(type='missing_utterance',start=.5,end=2.5),dict(type='missing_utterance',start=0,end=2)]
        self.assertEqual(localized_assignments(issues,truth),{0:1,1:0})

    def test_duplicate_and_invalid_events_do_not_create_extra_true_positives(self):
        event=dict(type='missing_utterance',start=0,end=2)
        issues=[event.copy(),event.copy(),dict(type='missing_utterance',start=float('nan'),end=2)]
        matched=localized_assignments(issues,[event])
        self.assertEqual(len(matched),1)
        self.assertNotIn(2,matched)


if __name__=='__main__':unittest.main()
