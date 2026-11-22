import importlib,numpy as np
RAISE=importlib.import_module('baselines.raise.pipeline').RAISE

class MockLLM:
 def validate_candidates(self,*args):return ['sound a','NONE']
 def describe_target(self,*args):return 'fixture'
 def answer(self,evidence,*args):return len(evidence)

def test_fallback_and_route_are_logged():
 m=RAISE(lambda *x:'IMAGINE',MockLLM(),lambda *a,**k:np.ones(5),lambda *a:np.ones(5),lambda x:float(np.mean(x*x)))
 r=m.answer(np.ones(5),'fixture',['a','b']);assert r['effective_route']=='DIRECT' and r['answer']==1
 assert 'NONE' in r['fallback_reason'] and len(r['stages'])==3

def test_extract_low_energy_falls_back():
 m=RAISE(lambda *x:'EXTRACT',MockLLM(),None,lambda *a:np.zeros(5),lambda x:float(np.mean(x*x)))
 r=m.answer(np.ones(5),'fixture',['a','b']);assert r['effective_route']=='DIRECT' and 'energy' in r['fallback_reason']

def test_valid_imagination_uses_all_reference_clips():
 class Valid(MockLLM):
  def validate_candidates(self,*args):return ['sound a','sound b']
 calls=[]
 def generator(prompt,**kw):
  calls.append((prompt,kw));return np.ones(5)
 m=RAISE(lambda *x:'IMAGINE',Valid(),generator,None,lambda x:0)
 r=m.answer(np.ones(5),'fixture',['a','b'])
 assert r['effective_route']=='IMAGINE' and r['answer']==3
 assert len(calls)==2 and calls[0][1]==dict(steps=50,guidance=7.,duration=5.)
