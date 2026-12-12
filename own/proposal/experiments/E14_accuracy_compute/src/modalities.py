"""Attribute actual model invocations under each policy and benchmark the small decision rule."""
import time
from study import *
d=aligned().query("split=='eval_set'");dst=out(14)
pol=pd.read_csv(out(11)/'policy_predictions.csv').merge(d[KEY+['speaker','duration']+[m+'_time' for m in MODELS]],on=KEY,validate='many_to_one')
lat=[]
for name,g in pol.groupby('policy'):
    is_q='Qwen' in name
    s=g.spatial_called*g.Spatial_time;v=g.acoustic_called*g.Acoustic_time
    l=g.language_called*g['Qwen_time' if is_q else 'Astra_time']
    # Local baseline S/V/Qwen used CPU. Astra returned service wall time, encompassing RPC and queueing.
    local=s+v+(l if is_q else 0);remote=0*l if is_q else l
    lat.append(dict(policy=name,n=len(g),errors=g.prediction.ne(g.speaker).sum(),sae=100*g.prediction.ne(g.speaker).mean(),
                    spatial_calls=g.spatial_called.sum(),voice_calls=g.acoustic_called.sum(),language_calls=g.language_called.sum(),
                    archive_local_wall_seconds=local.sum(),service_wall_seconds=remote.sum(),
                    serial_component_estimate_ms=1000*(local+remote).mean(),serial_component_p95_ms=1000*(local+remote).quantile(.95),
                    archive_local_rtf=local.sum()/g.duration.sum()))
csv(pd.DataFrame(lat),dst/'modality_call_cost.csv')
rec=pd.read_csv(out(10)/'failure_probabilities.csv').query("split=='eval_set'")
probs=list(zip(rec.Spatial,rec.Acoustic));benchmark=[]
def decide():
    return sum(1 for s,v in probs if s<v)
for _ in range(5):decide()
for j in range(30):
    start=time.perf_counter_ns()
    for _ in range(100):a=decide()
    benchmark.append((time.perf_counter_ns()-start)/(100*len(probs)))
dump(dict(cpu_decision='compare two precomputed failure probabilities; complete interpreter loop overhead included',
          repetitions=30,utterances=len(probs),median_ns=float(np.median(benchmark)),p95_ns=float(np.quantile(benchmark,.95)),
          scope='Archived per-call wall sums are an accounting estimate, not an end-to-end latency measurement. Feature extraction, model start and concurrent GPU jobs are not part of this microbenchmark. No GPU kernels were launched.'),dst/'decision_benchmark.json')
