import json
import numpy as np
from experiments.locata_verify_sentences import CFG,acoustic_match


def test_complete_sentence_requires_both_waveform_identity_and_complete_containment():
    rng=np.random.default_rng(2026)
    source=np.r_[np.zeros(4800),rng.normal(size=48000),np.zeros(4800)]
    before=rng.normal(size=19200)
    after=rng.normal(size=19200)
    target=np.r_[before,source,after]
    rules=json.loads(CFG.read_text())
    exact=acoustic_match(source,target,rules)
    assert exact['accept'] and exact['lag_8k_samples']==len(before)//6
    assert not acoustic_match(source,target[:42000],rules)['accept']
    assert not acoustic_match(source,rng.normal(size=len(target)),rules)['accept']
