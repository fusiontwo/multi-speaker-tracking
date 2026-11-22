"""Paper-faithful control flow with explicit backend protocol, never heuristic routing.

Backends must be real GPT-4o-mini, a paper Audio LLM, Stable Audio Open 1.0,
and SAM-Audio. Exact author prompts and energy definition were not released;
this orchestration alone is NOT a completed RAISE reproduction.
"""
import time
import numpy as np

class RAISE:
    def __init__(self,router,audio_llm,generator,extractor,energy_fn,energy_threshold=.01):
        self.router=router;self.llm=audio_llm;self.generator=generator;self.extractor=extractor
        self.energy_fn=energy_fn;self.threshold=energy_threshold
    def answer(self,audio,question,choices):
        trace=[];t0=time.perf_counter()
        def call(stage,fn,*args,**kwargs):
            start=time.perf_counter()
            try:return fn(*args,**kwargs)
            finally:trace.append(dict(stage=stage,seconds=time.perf_counter()-start))
        route=call('semantic_router',self.router,question,choices)
        if route not in ['DIRECT','IMAGINE','EXTRACT']:raise ValueError('Invalid router output')
        effective=route;reason=None;evidence=[audio]
        if route=='IMAGINE':
            try:
                prompts=call('candidate_validation',self.llm.validate_candidates,audio,question,choices)
                if len(prompts)!=len(choices) or any(x is None or x=='NONE' for x in prompts):raise ValueError('Candidate maps to NONE')
                refs=[call('auditory_imagination',self.generator,prompt,steps=50,guidance=7.,duration=5.) for prompt in prompts]
                if any(np.asarray(x).size==0 or not np.isfinite(x).all() for x in refs):raise ValueError('Invalid synthesis')
                evidence=[audio]+refs
            except Exception as e:effective='DIRECT';reason=f'{type(e).__name__}: {e}'
        elif route=='EXTRACT':
            try:
                description=call('sound_description',self.llm.describe_target,audio,question,choices)
                extracted=call('sam_audio_extraction',self.extractor,audio,description)
                if np.asarray(extracted).size==0 or not np.isfinite(extracted).all():raise ValueError('Invalid extraction')
                energy=call('extraction_validation',self.energy_fn,extracted)
                if energy<self.threshold:raise ValueError('Low extracted energy')
                evidence=[extracted]
            except Exception as e:effective='DIRECT';reason=f'{type(e).__name__}: {e}'
        if effective=='DIRECT':evidence=[audio]
        answer=call('contextual_inference',self.llm.answer,evidence,question,choices)
        return dict(answer=answer,route=route,effective_route=effective,fallback_reason=reason,stages=trace,total_seconds=time.perf_counter()-t0)
