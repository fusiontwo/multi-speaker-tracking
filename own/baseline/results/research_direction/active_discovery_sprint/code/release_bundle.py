"""Require all deployable test decisions before test reference extraction."""
from common import OUT,cohort,digest,read,save
from design import verify

def bundle():
    verify()
    files=['design_lock.json','test_blind_receipt.json','test_gate_receipt.json','test_equal_cost_seal.json','test_separator_seal.json','test_shared_receipt.json','anchor_seal.json']
    expected={r['session'] for r in cohort('dev')}
    assert {p.stem for p in (OUT/'reference_receipts').glob('*.json')}==expected
    save(OUT/'test_blind_bundle.json',dict(artifacts={f:digest(OUT/f) for f in files},reference_receipts_before_test=len(expected),
         eligibility='All independent blind outputs present before official test waveform attribution.'))
if __name__=='__main__':bundle()
