import json
from pathlib import Path
import pytest

from evaluation.io import digest


def test_development_threshold_is_bound_to_the_exact_model_and_separate_meetings(tmp_path):
    from baselines.beyond_der.operating_point import export
    weight=tmp_path/'w';weight.write_bytes(b'test weight')
    protocol=tmp_path/'protocol.json';receipt=tmp_path/'dev_threshold.json';out=tmp_path/'operating-point.json'
    spec=dict(grid=[.25,.5],dev=['a'],test=['b'],existence=.5,weights=digest(weight))
    protocol.write_text(json.dumps(spec))
    dev=dict(rates={'0.25':.50,'0.5':.51},threshold=.25,existence=.5,dev_recordings=1,protocol_sha=digest(protocol))
    receipt.write_text(json.dumps(dev))
    assert export(tmp_path,weight,out)['activity_threshold']==.25
    spec['test']=['a'];protocol.write_text(json.dumps(spec));dev['protocol_sha']=digest(protocol);receipt.write_text(json.dumps(dev))
    with pytest.raises(ValueError,match='roster'):export(tmp_path,weight,out)


def test_four_stream_permutation_carries_supervision_and_negative_enrollment_together():
    torch=pytest.importorskip('torch')
    pytest.importorskip('kaldiio')
    from baselines.mca_dcf_ds.train_four_stream import align_slots
    x=torch.tensor([[[1.],[2.],[3.]]])
    enroll=torch.tensor([[[10.],[20.],[30.],[40.]]])
    y=align_slots(dict(ref=x,labels=x,prior=enroll,emb=enroll),torch.tensor([3,2,0,1]))
    assert y['ref'].flatten().tolist()==[0.,3.,1.,2.]
    assert y['emb'].flatten().tolist()==[40.,30.,10.,20.]
    assert torch.equal(y['labels'],y['ref'])


def test_failed_or_wrong_weights_cannot_run_qualified_inference(tmp_path):
    pytest.importorskip('torch');pytest.importorskip('kaldiio')
    from baselines.mca_dcf_ds.infer_four_stream import require_acceptance
    weight=tmp_path/'w.pt';weight.write_bytes(b'model')
    cfg=Path('configs/mca_separation_acceptance.json')
    proto=tmp_path/'protocol.json';table=tmp_path/'sources.csv';receipt=tmp_path/'summary.json';table.write_text('table')
    proto.write_text(json.dumps(dict(config_sha256=digest(cfg),decoder='identity_stitched',decoder_code=digest('baselines/mca_dcf_ds/continuous_mc.py'),weights={str(weight):digest(weight)})))
    summary=dict(protocol=digest(proto),table=digest(table),conditions={k:{'passed':True} for k in ('1','2','4')},passed=True)
    receipt.write_text(json.dumps(summary));require_acceptance(receipt,weight)
    summary['conditions']['4']['passed']=False;receipt.write_text(json.dumps(summary))
    with pytest.raises(ValueError,match='fixed-identity'):require_acceptance(receipt,weight)
    summary['conditions']['4']['passed']=True;receipt.write_text(json.dumps(summary));weight.write_bytes(b'other')
    with pytest.raises(ValueError,match='fixed-identity'):require_acceptance(receipt,weight)


def test_continuous_decoder_keeps_enrolled_ids_and_uses_full_tail_context():
    np=pytest.importorskip('numpy')
    pytest.importorskip('torch')
    from baselines.mca_dcf_ds.continuous_mc import select_roster, valid_starts
    p=np.array([[.1,.2],[.9,.9],[.4,.5],[.6,.4]])
    assert select_roster(p,4).tolist()==[0,1,2,3]
    assert set(select_roster(p,2))=={1,3}
    for n in (997,202752,204800,407551):
        starts=valid_starts(n,204800,102400,1024)
        assert starts[0]==0 and len(starts)==len(set(starts))
        assert starts[-1]==max(0,n-202752)
        assert all(0<b-a<=102400 for a,b in zip(starts,starts[1:]))


def test_full_conformer_recomputation_preserves_gradients_and_batchnorm_state():
    torch=pytest.importorskip('torch')
    pytest.importorskip('kaldiio')
    from copy import deepcopy
    from baselines.mca_dcf_ds.repair_spatial_transfer import checkpoint_training_forward
    a=torch.nn.Sequential(torch.nn.Linear(7,8),torch.nn.BatchNorm1d(8),torch.nn.GELU(),torch.nn.Linear(8,2))
    b=deepcopy(a)
    checkpoint_training_forward(b)
    x=torch.randn(6,7)
    xa=x.clone().requires_grad_();xb=x.clone().requires_grad_()
    a(xa).square().sum().backward();b(xb).square().sum().backward()
    torch.testing.assert_close(xa.grad,xb.grad)
    for left,right in zip(a.parameters(),b.parameters(),strict=True):
        torch.testing.assert_close(left.grad,right.grad)
    for left,right in zip(a.buffers(),b.buffers(),strict=True):
        torch.testing.assert_close(left,right)
    assert int(b[1].num_batches_tracked)==1


def test_predecessor_export_crops_the_correct_enrolled_waveform(tmp_path):
    import numpy as np
    import soundfile as sf
    from baselines.mca_dcf_ds.segment_exports import export
    sr=16000
    t=np.arange(sr)/sr
    waves=np.stack([np.sin(2*np.pi*180*t),np.sin(2*np.pi*370*t)])
    prior=tmp_path/'estimated.rttm'
    prior.write_text('SPEAKER meeting 1 0.10 0.19 <NA> <NA> 0 <NA> <NA>\n'
                     'SPEAKER meeting 1 0.25 0.50 <NA> <NA> 1 <NA> <NA>\n')
    paths=export(prior,waves,tmp_path/'wav','meeting')
    assert len(paths)==1
    rendered,rate=sf.read(paths[0])
    sliced=waves[1,sr//4:3*sr//4]
    assert rate==sr and paths[0].name.startswith('1_meeting_')
    np.testing.assert_allclose(rendered,.99*sliced/np.abs(sliced).max(),atol=4e-5)


def test_duplicate_transcripts_require_different_speakers_and_intersecting_words():
    from experiments.mca_rttm_error_audit import duplicate_pairs
    def token(s,a,b,w='yes'):return dict(speaker=s,start=a,end=b,word=w)
    words=[token('A',0,1),token('A',.2,.4),token('B',.3,.8),token('C',.8,1.2),
           token('D',.5,.6,'no'),token('E',.5,.5)]
    assert set(duplicate_pairs(words))=={(0,2),(1,2),(0,3)}
