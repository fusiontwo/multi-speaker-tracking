import ast
from pathlib import Path
import torch
import pytest
from baselines.arraydps.selection import mixture_snr,select_maximum_likelihood


def test_exact_original_fcp_score_and_reference_only_selection():
    tree=ast.parse(Path('vendor/arraydps/src/FCP.py').read_text())
    fn=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='calc_snr')
    env={'torch':torch};exec(compile(ast.Module(body=[fn],type_ignores=[]),'author_calc_snr','exec'),env)
    g=torch.Generator().manual_seed(3);mix=torch.randn(4321,generator=g);outputs=torch.randn(2,4321,generator=g)
    torch.testing.assert_close(mixture_snr(mix,outputs),env['calc_snr'](None,mix,outputs.sum(0)),rtol=0,atol=0)
    assert select_maximum_likelihood([1,3,2,3,0])==1
    assert select_maximum_likelihood([-10,-9,-1,-7,-5])==2
    with pytest.raises(ValueError,match='five'):select_maximum_likelihood([1,2])
    with pytest.raises(ValueError,match='finite'):select_maximum_likelihood([1,2,3,float('nan'),5])
