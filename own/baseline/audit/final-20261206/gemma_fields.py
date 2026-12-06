"""Score numeric fields already generated on train/development, preserving source order and missing outputs."""
from collections import Counter
from pathlib import Path
import json, math,re,statistics,time

d=Path(__file__).resolve().parent
pat=re.compile(r'(azimuth_degrees|elevation_degrees|distance_meters)_([12])\s*=\s*(-?\d+(?:\.\d+)?|none)',re.I)
def parse(text):
    return {(k.lower(),int(i)):float(v) if v.lower()!='none' else None for k,i,v in pat.findall(text)}
def angle(a,b):return abs((a-b+180)%360-180)
def mean(x):return statistics.fmean(x) if x else None
def main():
    tick=time.monotonic()
    curves={}
    for path in sorted((d/'gemma/matched-dev').glob('dev-*.json')):
        exp=json.loads(path.read_bytes())
        splits={}
        for split in ('train','val'):
            results={}
            for field in ('azimuth_degrees','elevation_degrees','distance_meters'):
                truth_count=got=empty=spurious=0
                err=[];rotation_error=[];predhist=Counter();targethist=Counter()
                for row in (x for x in exp['rows'] if x['split']==split):
                    preds=[parse(r['text']) for r in row['generation']]
                    refs=list(map(parse,row['answer']))
                    for slot in (1,2):
                        answers=[r.get((field,slot)) for r in refs]
                        guessed=[r.get((field,slot)) for r in preds]
                        for j,true in enumerate(answers):
                            value=guessed[j] if j<len(guessed) else None
                            if true is None:
                                empty+=1;spurious+=int(value is not None)
                                continue
                            truth_count+=1;targethist[str(int(true))]+=1
                            if value is None:continue
                            predhist[str(int(value))]+=1;got+=1
                            e=angle(value,true) if field=='azimuth_degrees' else abs(value-true)
                            err.append(e/10 if field=='distance_meters' else e)
                        if field=='azimuth_degrees' and len(guessed)==len(answers)==2 and None not in (*guessed,*answers):
                            rotation_error.append(angle(guessed[1]-guessed[0],answers[1]-answers[0]))
                results[field]=dict(expected=truth_count,numeric=got,silent_targets=empty,numeric_for_silent=spurious,mae=mean(err),unit='meters' if field.startswith('distance') else 'degrees',
                       wrong_or_missing=truth_count-got+sum(e!=0 for e in err),target_histogram=targethist,generated_histogram=predhist)
                if field=='azimuth_degrees':results[field].update(directional_change_mae_deg=mean(rotation_error),numeric_pairs=len(rotation_error))
            splits[split]=results
        curves[exp['step']]=splits
    dest=d/'gemma-field-errors.json'
    tmp=dest.with_suffix('.pending');tmp.write_text(json.dumps(dict(steps=curves,seconds=time.monotonic()-tick,
              cohorts='stored training and development generated texts only',official_cells=0),indent=1)+'\n');tmp.replace(dest)
if __name__=='__main__':main()
