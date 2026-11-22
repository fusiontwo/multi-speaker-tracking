import numpy as np
import pytest
from evaluation.intervals import merge,intersect,subtract,by_speaker
from evaluation.metrics import diarization,si_sdr,word_errors,cluster_bootstrap
from evaluation.io import load_audio
from evaluation.spatial import scm,ipd,gcc_phat

def u(s,a,b):return dict(speaker=s,start=a,end=b)

def test_permutation_and_overlap():
 r=[u('a',0,2),u('b',1,3)];h=[u('x',1,3),u('y',0,2)]
 m=diarization(r,h,[[0,3]])
 assert m['DER']==0 and m['JER']==0 and m['mapping']=={'x':'b','y':'a'}

def test_miss_confusion_false_alarm():
 r=[u('a',0,2),u('b',1,3)];h=[u('x',0,3),u('y',3,4)]
 m=diarization(r,h,[[0,4]])
 assert m['miss_seconds']==1 and m['confusion_seconds']==1 and m['false_alarm_seconds']==1 and m['DER']==.75

def test_no_hypothesis_and_empty_reference():
 assert diarization([u('a',0,1)],[],[[0,2]])['JER']==1
 assert diarization([],[],[[0,2]])['DER'] is None

def test_clipping_duplicates_and_collar():
 r=[u('a',0,1),u('a',.5,1.5)]
 assert by_speaker(r)=={'a':[[0,1.5]]}
 m=diarization(r,[u('x',0,1.5)],[[.2,1.2]],collar=.1)
 assert m['DER']==0
 assert intersect([[0,3]],[[1,2]])==[[1,2]]
 assert subtract([[0,3]],[[1,2]])==[[0,1],[2,3]]

def test_overlap_excluded():
 m=diarization([u('a',0,2),u('b',1,2)],[u('x',0,1)],[[0,2]],skip_overlap=True)
 assert m['DER']==0

def test_signal_and_words():
 r=np.random.default_rng(0).normal(size=1000)
 assert si_sdr(r,3*r)>100
 with pytest.raises(ValueError):si_sdr(np.zeros(3),np.ones(3))
 assert word_errors('one two','one three four')['errors']==2

def test_channel_preservation(tmp_path):
 import soundfile as sf
 x=np.random.default_rng(2).normal(size=(1600,4)).astype('float32')/10;p=tmp_path/'x.wav';sf.write(p,x,16000,subtype='FLOAT')
 rec={'audio_paths':[str(p)]};y,sr=load_audio(rec,.01,.08,[3,1]);assert sr==16000;np.testing.assert_array_equal(y,x[160:1280][:,[3,1]])
 with pytest.raises(ValueError):load_audio(rec,channels=[1,1])
 with pytest.raises(ValueError):load_audio({'audio_paths':[str(p),str(p)]})

def test_spatial_hermitian_and_delay():
 rng=np.random.default_rng(5);z=rng.normal(size=(3,4,10))+1j*rng.normal(size=(3,4,10));R=scm(z)
 np.testing.assert_allclose(R,R.conj().transpose(0,2,1),atol=1e-12)
 assert np.linalg.eigvalsh(R).min()>0
 np.testing.assert_allclose(ipd(np.stack([z[0],z[0]])),0,atol=1e-12)
 x=rng.normal(size=1024);audio=np.stack([x,np.r_[np.zeros(3),x[:-3]]],axis=1)
 assert gcc_phat(audio,16000,max_lag_samples=20)[0]==3/16000

def test_single_cluster_has_no_fake_ci():
 assert cluster_bootstrap([{'session':'a','x':1}], 'x')['ci_low'] is None

def test_nist_collar_is_half_width_parameter():
 m=diarization([u('a',1,2)],[u('x',1.15,2)],[[0,3]],collar=.1)
 assert m['reference_speaker_seconds']==pytest.approx(.8)
 assert m['miss_seconds']==pytest.approx(.05)
