"""Apply the released notebook's physical head display to retained RSL logits."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.io import digest
from experiments.rsl_test_localization import ROOT, RELEASE, inventory
from scripts.serial_experiments import save


NOTEBOOK=Path('vendor/phasecoder/colabs/localization_demo_colab.ipynb')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('cohort',choices=['first60','whole'])
    args=parser.parse_args()
    code=[''.join(cell['source']) for cell in json.loads(NOTEBOOK.read_text())['cells'] if cell['cell_type']=='code']
    cells=[cell for cell in code if 'azimuth_bins_deg =' in cell]
    definitions=['num_azimuth_bins = hparams.num_output_azimuths - 1',
                 'azimuth_bins_deg = np.linspace(0, 360, num_azimuth_bins, endpoint=False)',
                 'distance_bins_m = np.linspace(0.1, 6.0, hparams.num_output_distance)',
                 'if pred_azimuth_idx < num_azimuth_bins:', 'pred_dist_m = distance_bins_m[pred_dist_idx]']
    if len(cells)!=1 or not all(definition in cells[0] for definition in definitions):
        raise ValueError('Upstream notebook decoding changed')
    if args.cohort=='whole':
        source=ROOT/'whole_test_directory.json'
        if not (RELEASE/'complete.json').is_file():
            raise ValueError('Verified complete release required')
        names={Path(row['path']).stem:row['sha256'] for row in inventory()}
    else:
        source=ROOT/'recovered_first60/native_scores.json'
        receipt=json.loads((ROOT/'recovered_first60/completion.json').read_text())
        names={}
        for stem,sha in receipt['receipts'].items():
            p=ROOT/stem/'complete.json'
            if digest(p)!=sha:raise ValueError('Changed prefix recording receipt')
            names[stem]=json.loads(p.read_text())['input_sha256']
    original=json.loads(source.read_text())
    if len(names)!=original['recordings']:
        raise ValueError('Different original cohort')
    rows=[]
    for name,sha in sorted(names.items()):
        p=ROOT/name
        r=json.loads((p/'complete.json').read_text())
        if r['input_sha256']!=sha or r['protocol_sha256']!=original['protocol_sha256']:
            raise ValueError('Changed input or prediction protocol')
        for output in r['outputs']:
            pred=p/(output['mode']+'.npz')
            if digest(pred)!=output['sha256']:raise ValueError('Changed published-model output')
            with np.load(pred) as probs:
                a=probs['azimuth'];d=probs['distance'];e=probs['elevation'];active=probs['vad_fraction']>=.5
                if (a.shape[1],d.shape[1],e.shape[1])!=(38,13,18):
                    raise ValueError('Unexpected localization heads')
                az=a.argmax(1);dist=d.argmax(1);el=e.argmax(1)
                az_grid=np.linspace(0,360,a.shape[1]-1,endpoint=False)
                dist_grid=np.linspace(.1,6.,d.shape[1])
                for frame in np.flatnonzero(active):
                    index=az[frame]
                    direction=az_grid[index] if index<len(az_grid) else np.nan
                    error=abs((direction-r['azimuth_deg']+180)%360-180)
                    dist_error=abs(dist_grid[dist[frame]]-r['distance_m'])
                    rows.append(dict(recording=name,profile=output['mode'],frame=frame,source_azimuth_deg=r['azimuth_deg'],
                        source_distance_m=r['distance_m'],azimuth_bin=index,distance_bin=dist[frame],elevation_bin=el[frame],
                        notebook_azimuth_deg=direction,azimuth_error_deg=error,correct_at_10=error<=10,
                        distance_last_class=dist[frame]==12,notebook_display_distance_m=dist_grid[dist[frame]],
                        notebook_display_distance_error_m=dist_error))
    f=pd.DataFrame(rows)
    folder=ROOT/('colab_'+args.cohort);folder.mkdir(exist_ok=True)
    table=folder/'active_frames.csv.gz';f.to_csv(table,index=False,compression={'method':'gzip','mtime':0})
    results=[]
    for mode,g in f.groupby('profile'):
        old=next(row for row in original['profiles'] if row['profile']==mode)
        if (len(g)!=old['active_frames'] or g.azimuth_error_deg.isna().sum()!=old['abstentions']
                or (~g.distance_last_class).sum()!=old['distance_coverage']):
            raise ValueError('Model-output denominator parity failed')
        meetings=g.groupby('recording').correct_at_10.agg(['sum','size']).to_numpy()
        draws=np.random.default_rng(2026).integers(0,len(meetings),(4000,len(meetings)))
        sims=meetings[draws].sum(1)
        results.append(dict(profile=mode,active_frames=len(g),azimuth_abstentions=int(g.azimuth_error_deg.isna().sum()),
            colab_acc10=float(g.correct_at_10.mean()),accuracy_recording_CI95=np.quantile(sims[:,0]/sims[:,1],[.025,.975]).tolist(),
            colab_azimuth_conditional_MAE_deg=g.azimuth_error_deg.mean(),distance_last_class=int(g.distance_last_class.sum()),
            colab_display_distance_MAE_all_m=g.notebook_display_distance_error_m.mean(),
            colab_conditional_physical_distance_MAE_m=g.loc[~g.distance_last_class,'notebook_display_distance_error_m'].mean(),
            signed_diagnostic_acc10=old['signed_accuracy10']))
    save(folder/'summary.json',dict(recordings=len(names),conditions=results,source_sha256=digest(source),
        frame_sha256=digest(table),notebook_sha256=digest(NOTEBOOK),code_sha256=digest(__file__),
        scope='Post-hoc decoder audit on the frozen JAX outputs and identical active frames. The original public notebook '
              'decodes 37 unsigned azimuth bins with endpoint excluded. It assigns a distance to every bin, including '
              'index 12. The README describes that bin as no-source. Both the literal display statistic and physical-class '
              'conditional metric are retained. The notebook displays elevation as a class index only. The signed '
              'diagnostic was specified separately. Neither scores an undisclosed original benchmark pipeline.'))


if __name__=='__main__':
    main()
