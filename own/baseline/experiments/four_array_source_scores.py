"""Rescore archived native source images on the exact matched NOTSOFAR simulation clock."""
import importlib.util
import json
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
from evaluation.io import digest, read_jsonl,write_jsonl
from evaluation.metrics import si_sdr
from experiments.notsofar_extractor_analysis import OUT as OLD,MCA, full_outputs
from experiments.four_array_validation import ROOT
from scripts.serial_experiments import save

def main():
    src=Path('vendor/arraydps/sdr.py')
    spec=importlib.util.spec_from_file_location('official_arraydps_sdr',src)
    official=importlib.util.module_from_spec(spec);spec.loader.exec_module(official)
    cuts=read_jsonl(OLD/'manifest.jsonl')
    prev={(r['crop'],r['slot']):r for r in read_jsonl(OLD/'sources.jsonl')}
    mca={(r['source'],r['crop_start_sample'],r['slot']):r for r in read_jsonl(MCA/'sources.jsonl')}
    rows=[];replays=0
    for r in cuts:
        cut=r['session'];ids=r['reference_slots'];m=mca[r['source'],r['start'],ids[0]]
        region=slice(m['score_start']//2+32,m['score_end']//2-32)
        assert digest(r['original_arrays'])==r['original_sha256']
        cols=json.loads(Path(r['metadata']).read_text())['columns']
        with np.load(r['original_arrays']) as z:
            raw=resample_poly(z['mixture'][:,0]/float(cols['mixture_scale']['values']),1,2)[region]
            truth=resample_poly(z['gt_spk_direct_early_echoes'][:,0,:]/float(cols['gt_spk_direct_early_echoes_scale']['values']),1,2,axis=0)[region,ids].T
        for subset in ['four','seven']:
            d=OLD/cut/subset;run=json.loads((d/'run.json').read_text());assert run['steps']==400
            out=full_outputs(d,'trial0_reference_s{}.wav',len(ids),8000)[:,region]
            for i,slot in enumerate(ids):
                p=prev[cut,slot];stream=p['array_'+subset+'_stream'];y=out[stream];ref=truth[i]
                record=dict(crop=cut,scene=r['source'],slot=slot,assigned_stream=stream,channels=len(run['channels']))
                for name,x in [('raw',raw),('separated',y)]:
                    record[name]=dict(SI_SDR=si_sdr(ref,x),upstream_SDR=float(official.calc_sdr(x[None],ref[None])[0]),
                        waveform_SDR=float(10*np.log10(np.sum(ref**2)/np.sum((ref-x)**2))))
                assert abs(record['separated']['SI_SDR']-record['raw']['SI_SDR']-p['array_'+subset])<1e-7
                replays+=1;rows.append(record)
    write_jsonl(ROOT/'aligned_source_scores.jsonl',rows)
    summary={}
    for channels in [4,7]:
        g=[r for r in rows if r['channels']==channels]
        summary[str(channels)]={k:{m:float(np.mean([r[k][m] for r in g])) for m in ['SI_SDR','upstream_SDR','waveform_SDR']} for k in ['raw','separated']}
    save(ROOT/'aligned_source_summary.json',dict(scenes=len({r['scene'] for r in rows}),crops=len(cuts),targets=len(prev),
        score_pairs=replays,summary=summary,official_score_source=digest(src),rows=digest(ROOT/'aligned_source_scores.jsonl'),
        scope='Released simulated validation crops, known source count, direct-plus-early mic0 image; optimal one-to-one SI-SDR permutation at scoring only. Original calc_sdr is scale-invariant without demeaning. Waveform SDR is scale-dependent and uses no distortion filter. Full meetings have no aligned images.'))
if __name__=='__main__':main()
