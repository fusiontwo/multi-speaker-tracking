import itertools
import unittest
import numpy as np
from motivation.metrics import errors,diarization_metrics,sisdr,budget_oracle,cpwer
from motivation.real import match_words
from motivation.synthetic import delay,ds,microphones,SR

class ResearchInvariants(unittest.TestCase):
    def test_cpwer_counts_extra_streams(self):
        ref=[dict(speaker='a',start=0,end=1,text='hello world')]
        hyp=[dict(speaker='x',start=0,end=.4,word='hello'),dict(speaker='x',start=.4,end=.8,word='world'),dict(speaker='z',start=2,end=3,word='extra')]
        r=cpwer(ref,hyp)
        self.assertEqual(r['extra_stream_insertions'],1)
        self.assertEqual(r['cpwer'],.5)

    def test_wer_and_deletion(self):
        self.assertEqual(errors('one two three','one')['deletions'],2)
        self.assertEqual(errors('one two','')['empty'],1)
        self.assertGreater(errors('one','a b c d')['wer'],1)

    def test_permutation_and_overlap_der(self):
        r=[dict(start=0,end=2,speaker='a'),dict(start=1,end=3,speaker='b')]
        h=[dict(start=0,end=2,speaker='x'),dict(start=1,end=3,speaker='y')]
        self.assertEqual(diarization_metrics(r,h,3)['der'],0)
        self.assertAlmostEqual(diarization_metrics(r,h[:1],3)['der'],.5)

    def test_no_word_double_count(self):
        r=[dict(id='a',speaker='s',start=0,end=1),dict(id='b',speaker='s',start=.5,end=1.5)]
        h=[dict(start=.6,end=.8,word='hello',speaker='x')]
        out=match_words(r,h,{'x':'s'})
        self.assertEqual(sum(len(s.split()) for s in out.values()),1)

    def test_budget_against_exhaustive(self):
        rng=np.random.default_rng(3)
        for _ in range(20):
            costs=rng.uniform(.1,3,(4,3));gains=rng.integers(0,2,(4,3));budget=3.
            selected,spent=budget_oracle(costs,gains,budget)
            best=0
            for actions in itertools.product([-1,0,1,2],repeat=4):
                c=sum(costs[i,j] for i,j in enumerate(actions) if j>=0)
                g=sum(gains[i,j] for i,j in enumerate(actions) if j>=0)
                if c<=budget:best=max(best,g)
            self.assertEqual(len(selected),best);self.assertLessEqual(spent,budget)

    def test_gain_invariance(self):
        rng=np.random.default_rng(3);r=rng.normal(size=10000);x=r+rng.normal(size=10000)*.4
        self.assertAlmostEqual(sisdr(r,x),sisdr(r,2*x),places=8)

    def test_beamformer_delay_sign(self):
        t=np.arange(16000)/SR;x=np.sin(2*np.pi*500*t)*np.hanning(len(t));pos=np.array([1.,.3,.1]);m=microphones()
        d=np.linalg.norm(m-pos,axis=1);obs=np.stack([delay(x,dd/343,len(x))/dd for dd in d],1)
        y=ds(obs,pos,np.arange(16));self.assertGreater(sisdr(obs[:,0],y),25)

if __name__=='__main__':unittest.main()
