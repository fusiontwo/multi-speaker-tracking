"""Check entry/exit chronology and numeric leaf addressing without loading a model."""
import copy
from dataclasses import dataclass
from pathlib import Path
import runpy
import unittest

HERE=Path(__file__).resolve().parent
code=runpy.run_path(str(HERE/'first_chunk.py'))
order_type=code['CallOrder']
compare=code['compare']
def trace(side='A', parent=2, inner=3, output=5):
    clock=order_type()
    clock.enter('parent',dict(value=parent))
    clock.enter('same',dict(value=inner))
    clock.enter('same',dict(value=4))
    clock.finish('same','module',5)
    clock.finish('same','module',output)
    clock.finish('parent','module',7)
    return dict(ids=['x'],lengths=[32],chunk=1,calls=clock.calls,first_posterior=7,
                side=side,archived={'x':{'matches':True}})


class OrderTest(unittest.TestCase):
    def test_identical(self):
        result=compare(trace(),trace('B'))
        self.assertIsNone(result['first_observed_module_boundary'])
        self.assertIsNone(result['first_different_module_output'])

    def test_parent_input_hidden_by_unchanged_return(self):
        result=compare(trace(),trace('B',parent=6,output=9))
        self.assertEqual(result['first_different_module_output']['name'],'same')
        b=result['first_observed_module_boundary']
        self.assertEqual((b['name'],b['group'],b['event'],b['call']),('parent','inputs',0,2))

    def test_reentrant_input_cancels(self):
        result=compare(trace(),trace('B',inner=6))
        self.assertIsNone(result['first_different_module_output'])
        b=result['first_observed_module_boundary']
        self.assertEqual((b['entry'],b['event'],b['call'],b['group']),(1,1,1,'inputs'))

    def test_return_only(self):
        result=compare(trace(),trace('B',output=6))
        b=result['first_observed_module_boundary']
        self.assertEqual((b['event'],b['call'],b['group'],b['inputs_equal']),(4,1,'output',True))

    def test_in_place_mutation_keeps_entry_value(self):
        clock=order_type()
        value=[3,4]
        # leaves() converts a native argument into an independent descriptor in the pre-hook.
        clock.enter('op',code['leaves'](value,MockTorch))
        value[0]=0
        clock.finish('op','inplace',code['leaves'](value,MockTorch))
        self.assertEqual(clock.calls[0]['inputs'],[3,4])
        self.assertEqual(clock.calls[0]['output'],[0,4])

    def test_invalid_chronology(self):
        a=trace()
        for pairs in [(2,2),(1,4),(32,40)]:
            b=copy.deepcopy(a)
            b['calls'][0].update(entry=pairs[0],exit=pairs[1])
            with self.assertRaises(AssertionError):
                compare(b,b)

    def test_nested_dataclass_leaf(self):
        @dataclass
        class State:
            cache: object
        v=(State(cache={'x':[7]}),)
        self.assertEqual(code['tensor_at'](v,[0,'cache','x',0]),7)

    def test_previous_gelu_triplets(self):
        code['control']()
        code['gelu_control']()


class MockTorch:
    @staticmethod
    def is_tensor(x):
        return False


if __name__=='__main__':
    unittest.main(verbosity=2)
