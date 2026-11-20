import unittest
import numpy as np
from aslbench.metrics import diarization,wer,sisdr
from aslbench.spatial import extract,gcc_phat

class Invariants(unittest.TestCase):
    def test_overlap_and_permutation(self):
        r=[dict(speaker='a',start=0.,end=2.),dict(speaker='b',start=1.,end=3.)]
        h=[dict(speaker='x',start=0.,end=2.),dict(speaker='y',start=1.,end=3.)]
        self.assertEqual(diarization(r,h,3)['der'],0.)
        d=diarization(r,h[:1],3)
        self.assertAlmostEqual(d['der'],.5)
        self.assertAlmostEqual(d['overlap_speaker_recall'],.5)
    def test_exact_boundaries(self):
        r=[dict(speaker='a',start=.003,end=.009)]
        self.assertAlmostEqual(diarization(r,[],1)['miss_seconds'],.006)
        self.assertEqual(diarization(r,[],1)['der'],1.)
    def test_wer_insertions(self):
        e=wer('one two','one two three');self.assertEqual(e['insertions'],1)
        self.assertEqual(wer('','one')['errors'],1)
    def test_spatial_controls(self):
        x=np.random.default_rng(1).normal(size=16000).astype(np.float32)
        z=extract(np.repeat(x[:,None],16,axis=1))
        self.assertEqual(z['stft'].shape,(97,257,16))
        self.assertEqual(z['features'].shape,(97,257,46))
        self.assertEqual(z['features_ild'].shape,(97,257,61))
        np.testing.assert_allclose(z['features'][...,16:31],1,atol=1e-6)
        np.testing.assert_allclose(z['features'][...,31:],0,atol=1e-6)
        np.testing.assert_allclose(z['scm'],z['scm'].swapaxes(-1,-2).conj(),atol=1e-6)
        self.assertGreater(np.linalg.eigvalsh(z['scm']).min(),-1e-6)
        self.assertEqual(gcc_phat(x,np.pad(x[:-7],(7,0)))[0],-7)
    def test_sisdr_scale(self):
        rng=np.random.default_rng(1);x=rng.normal(size=10000);y=x+.2*rng.normal(size=len(x))
        self.assertAlmostEqual(sisdr(x.copy(),y.copy()),sisdr(x.copy(),2*y.copy()),6)
    def test_mvdr_duplicated_channels(self):
        from css.css_with_conformer.utils.mvdr_util import calc_bfcoeffs
        scm=np.ones((5,7,7),np.complex64)
        w=calc_bfcoeffs(scm,scm)
        self.assertTrue(np.isfinite(w).all())
        np.testing.assert_allclose(w.sum(-1),1.,atol=1e-6)
    def test_measured_transfer_mvdr(self):
        from aslbench.spatial_experiment import mvdr
        from scipy.signal import fftconvolve
        rng=np.random.default_rng(7);s=rng.normal(size=16000).astype(np.float32);q=rng.normal(size=16000).astype(np.float32)
        h=np.zeros((64,4));g=np.zeros_like(h)
        for m in range(4):h[2*m,m]=1;g[6-2*m,m]=1
        x=np.stack([fftconvolve(s,h[:,m])[:len(s)] for m in range(4)],1)
        v=np.stack([fftconvolve(q,g[:,m])[:len(q)] for m in range(4)],1)
        y=mvdr(x+v,v,h,list(range(4)))
        self.assertGreater(sisdr(x[:,0].copy(),y.copy())-sisdr(x[:,0].copy(),(x+v)[:,0].copy()),3.)
    def test_lexical_matching_does_not_duplicate_reference(self):
        from aslbench.language_experiment import lexical_matches
        ref=[dict(speaker='a',words=[dict(symbol='hello',start=1.,end=2.)])]
        hyp=[dict(word='hello',start=1.,end=2.),dict(word='hello',start=1.,end=2.)]
        self.assertEqual(len(lexical_matches(ref,hyp)),1)
    def test_audio_literal_preserves_content_and_alias(self):
        from aslbench.language_experiment import parse_json
        from aslbench.audio_language_experiment import canonical_turns
        raw="{'turns': [{'speaker_id': 'speaker_1', 'text': 'hello'}]}"
        self.assertEqual(canonical_turns(dict(raw=raw,parsed=parse_json(raw))),[dict(speaker='speaker_1',text='hello')])
        self.assertEqual(canonical_turns(dict(raw='hello',parsed=None)),[dict(speaker='unassigned',text='hello')])
    def test_audio_schema_requires_explicit_turns(self):
        from aslbench.audio_language_experiment import valid_turn_schema
        self.assertFalse(valid_turn_schema(dict(parsed=None)))
        self.assertFalse(valid_turn_schema(dict(parsed={'speaker_num':1})))
        self.assertFalse(valid_turn_schema(dict(parsed={'turns':[{'text':'hello'}]})))
        self.assertTrue(valid_turn_schema(dict(parsed={'turns':[{'speaker_id':'a','text':'hello'}]})))
        self.assertTrue(valid_turn_schema(dict(parsed={'turns':[]})))
    def test_temporal_factorial_activity(self):
        from aslbench.session_factorial import activity_schedule
        for n in [4,8,10]:
            for k,overlap in [(1,0),(2,.2),(3,.6)]:
                mask,ref=activity_schedule(n,k,overlap,7)
                self.assertEqual(len({r['speaker'] for r in ref}),n)
                activity=mask.sum(0)
                self.assertEqual(int(activity.max()),k)
                self.assertAlmostEqual(float(np.mean(activity>=2)),overlap)
                self.assertTrue(np.all(activity>=1))
    def test_missing_content_distinct_from_attribution(self):
        from aslbench.fusion_experiment import attribution_score
        r=[dict(speaker='a',start=0.,end=1.,text='hello world')]
        m=attribution_score(r,[],1.)['utterances'][0]
        self.assertTrue(m['content_missing']);self.assertFalse(m['success'])
    def test_fragmented_speakers_are_all_scored(self):
        import meeteval
        from aslbench.scoring import cp_and_tcp,extended_cp_score
        ref=meeteval.io.SegLST([dict(session_id='x',speaker='r',start_time=0.,end_time=1.,words='correct')])
        hyp=meeteval.io.SegLST([dict(session_id='x',speaker=f'h{i}',start_time=0.,end_time=1.,words='correct' if i==0 else 'extra') for i in range(71)])
        for score in cp_and_tcp(ref,hyp):
            self.assertEqual(score.errors,70);self.assertEqual(score.insertions,70)
            self.assertEqual(score.falarm_speaker,70);self.assertEqual(len(score.assignment),71)
        small=meeteval.io.SegLST(hyp.segments[:3])
        a=meeteval.wer.cp_word_error_rate(ref,small);b=extended_cp_score(ref,small)
        self.assertEqual(a,b)
        a=meeteval.wer.time_constrained_minimum_permutation_word_error_rate(ref,small,collar=5)
        self.assertEqual(a,extended_cp_score(ref,small,collar=5))
    def test_missing_model_tail_remains_scored(self):
        from aslbench.common import model_output_length
        ref=np.random.default_rng(3).normal(size=98720).astype(np.float32)
        estimate=model_output_length(ref[:-160],len(ref))
        self.assertEqual(len(estimate),len(ref));np.testing.assert_array_equal(estimate[:-160],ref[:-160])
        self.assertTrue(np.all(estimate[-160:]==0))
        self.assertLess(sisdr(ref.copy(),estimate.copy()),sisdr(ref.copy(),ref.copy()))
        with self.assertRaises(ValueError):model_output_length(ref[:-513],len(ref))
    def test_silent_stream_cannot_win_oracle_assignment(self):
        from aslbench.metrics import best_scored_stream
        ref=np.random.default_rng(5).normal(size=16000)
        self.assertIsNone(sisdr(ref.copy(),np.zeros_like(ref)))
        self.assertEqual(best_scored_stream([None,-20.,-5.]),2)

if __name__=='__main__':unittest.main()
