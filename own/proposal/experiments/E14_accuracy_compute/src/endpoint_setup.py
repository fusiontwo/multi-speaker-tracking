"""Freeze the voice-margin gate using development meetings before waveform benchmarking."""
from scipy.special import softmax
from study import ROOT, RID, KEY, aligned, csv, dump, np, pd, out
import json

dst=out(14)
policy=json.loads((out(11)/'policy_config.json').read_text())
dev=aligned().query("split=='dev_set'").set_index(KEY)
scores=json.loads((out(10)/'candidate_scores.json').read_text())
records=[]
for sample in scores:
    key=tuple(sample[k] for k in KEY)
    if key not in dev.index:continue
    speakers=sorted(sample['voice_scores'])
    cos=np.array([sample['voice_scores'][s] for s in speakers])
    angle=np.array([sample['spatial_scores'][s] for s in speakers])
    voice=speakers[cos.argmax()]
    mix=speakers[(softmax(cos/policy['voice_temp'])+softmax(-angle/policy['spatial_temp'])).argmax()]
    records.append(dict(meeting_id=key[0],utterance_id=key[1],margin=np.diff(np.sort(cos)[-2:]).item(),
                        acoustic=voice,uniform=mix,truth=dev.loc[key,'speaker']))
z=pd.DataFrame(records)
assert len(z)==len(dev) and set(z.meeting_id)==set(policy['dev_meetings'])
grid=[]
for fraction in (0,.05,.10,.15,.20,.25):
    threshold=-1. if fraction==0 else float(z.margin.quantile(fraction,interpolation='lower'))
    calls=z.margin<threshold
    err=np.where(calls,z.uniform,z.acoustic)!=z.truth
    grid.append(dict(fraction=fraction,threshold=threshold,calls=int(calls.sum()),errors=int(err.sum())))
choice=min(grid,key=lambda r:(r['errors'],r['calls']))
csv(pd.DataFrame(grid),dst/'endpoint_dev_candidates.csv')
dump(dict(margin_threshold=choice['threshold'],development_calls=choice['calls'],development_errors=choice['errors'],
          development_n=len(z),development_meetings=sorted(z.meeting_id.unique()),official_eval_meetings=policy['eval_meetings'],
          voice_temp=policy['voice_temp'],spatial_temp=policy['spatial_temp'],duration_threshold=policy['duration_threshold'],
          policies=['voice','spatial','uniform','duration','margin'],
          definition='At most 25% extra spatial calls on development. Best development identity accuracy, then fewest calls. Uniform fusion after triggering; only incoming voice and its enrollment available to the gate.',
          timing='Fixed enrollment and already resident models. Offline utterance endpoint to identity, including WAV opens, reading, preprocessing, inference, fusion and decision. Causal after endpoint only; past extra channels require a buffer. No recording-device or ASR latency.'),
     dst/'endpoint_config.json')
