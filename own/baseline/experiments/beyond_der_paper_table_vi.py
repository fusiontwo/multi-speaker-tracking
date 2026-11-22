"""Re-score the crowded VoxConverse and AISHELL-4 rows of Table VI from saved first stops."""
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from evaluation.intervals import by_speaker
from evaluation.io import digest
from experiments.voxconverse_analysis import read_rttm
from scripts.serial_experiments import save


# Percentages and signed speaker-count differences printed in Beyond DER, Table VI.
PAPER = {'voxconverse': {'baseline': (29,59,-.99), 'hybrid_alpha2': (38,66,-.61)},
         'aishell4': {'baseline': (65,85,-.55), 'hybrid_alpha2': (70,100,-.10)}}
BASE = Path('results/metrics')
TABLES = Path('results/tables')


def read(path):
    return json.loads(path.read_text())


def write(path, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    tmp.replace(path)


def reference_count(raw,seconds):
    return len(by_speaker(read_rttm(raw),[[0,seconds]]))


def main():
    tables=[]; individual=[]; paired=[]
    out=BASE/'beyond_der_paper_table_vi'
    out.mkdir(exist_ok=True)
    inputs={}
    for domain, published in PAPER.items():
        root=BASE/('beyond_der_'+domain)
        complete=read(root/'complete.json'); protocol=read(root/'protocol.json')
        if complete['protocol_sha256']!=digest(root/'protocol.json'):
            raise ValueError('Different original evaluation protocol')
        inputs[str(root/'complete.json')]=digest(root/'complete.json')
        weights=protocol['weights' if domain=='voxconverse' else 'checkpoints']
        table=TABLES/(domain+'_session_scores.csv')
        inputs[str(table)]=digest(table)
        with table.open() as f:
            previous={(v['session'],v['profile']):v for v in csv.DictReader(f)}
        scores=[]
        if domain=='voxconverse':
            annotations=root/'annotations.zip'
            if digest(annotations)!=protocol['annotation_zip_sha256']:
                raise ValueError('Changed VoxConverse annotation archive')
            with ZipFile(annotations) as archive:
                for member in archive.namelist():
                    if '/test/' not in member or not member.endswith('.rttm'):
                        continue
                    session=Path(member).stem
                    receipt=read(root/session/'complete.json')
                    by_profile={v['profile']:v for v in receipt['outputs']}
                    for profile in published:
                        pred=root/session/(profile+'.json')
                        if digest(pred)!=by_profile[profile]['prediction_metric_sha256']:
                            raise ValueError('Changed VoxConverse prediction')
                        trace=read(pred)['metric']
                        ref=reference_count(archive.read(member),trace['audio_s'])
                        scores.append((session,profile,ref,trace['first_stop']))
        else:
            for filename,checksum in complete['prediction_receipts'].items():
                path=root/'predictions'/filename
                if digest(path)!=checksum:
                    raise ValueError('Changed AISHELL-4 prediction')
                trace=read(path);session=trace['session']
                ref=reference_count((root/'references'/(session+'.rttm')).read_bytes(),trace['frames']/trace['sample_rate'])
                scores.extend((session,k,ref,trace['profiles'][k]['first_stop']) for k in published)
        expected=232 if domain=='voxconverse' else 20
        if len(scores)!=expected*2 or len({(s,p) for s,p,_,_ in scores})!=len(scores):
            raise ValueError('Incomplete test partition')
        grouped={}
        for session,profile,ref,count in scores:
            native=previous[session,profile]
            if ref!=int(native['reference_count']) or count!=int(native['first_stop']):
                raise ValueError('Local published table disagrees with original predictions or RTTM')
            if 5<=ref<=8:
                row=grouped.setdefault(session,{'dataset':domain,'session':session,'reference_count':ref})
                if row['reference_count']!=ref:
                    raise ValueError('Different underlying speaker counts')
                row[profile]=count
        rows=[grouped[s] for s in sorted(grouped)]
        individual.extend(rows)
        values={}
        for profile,(exact,within_one,bias) in published.items():
            error=np.array([r[profile]-r['reference_count'] for r in rows])
            values[profile]=np.column_stack([error==0,abs(error)<=1,error])
            n=len(rows)
            tables.append(dict(dataset=domain,profile=profile,test_recordings=expected,crowded_recordings=n,
                paper_exact_pct=exact,paper_within_one_pct=within_one,paper_count_bias=bias,
                local_exact=int((error==0).sum()),local_exact_pct=100*(error==0).mean(),
                local_within_one=int((abs(error)<=1).sum()),local_within_one_pct=100*(abs(error)<=1).mean(),
                local_count_bias=error.mean(),local_weight_sha256=weights[profile]))
        diff=values['hybrid_alpha2']-values['baseline']
        indices=np.random.default_rng(2026).integers(len(rows),size=(2000,len(rows)))
        bounds=np.quantile(diff[indices].mean(axis=1),[.025,.975],axis=0)
        paired.append(dict(dataset=domain,recordings=len(rows),newly_exact=int((diff[:,0]>0).sum()),
            lost_exact=int((diff[:,0]<0).sum()),metrics=['exact fraction','within-one fraction','signed count bias'],
            hybrid_minus_baseline=diff.mean(axis=0).tolist(),paired_recording_bootstrap_CI95=bounds.tolist()))
    table=TABLES/'beyond_der_paper_table_vi.csv'; per_record=out/'crowded_recordings.csv'
    write(table,tables);write(per_record,individual)
    save(out/'summary.json',dict(inputs=inputs, paper_sha256=digest('docs/papers/beyond_der.pdf'),
        table_sha256=digest(table),recordings_sha256=digest(per_record),code_sha256=digest(__file__),
        rows=tables,paired=paired,scope='Table VI, two public original evaluation domains. Local models used 128 real training recordings and a different initialization. The article does not publish a file-level selection list. Whole-recording bootstrap intervals do not model dependencies between rooms or recordings from the same show. DIHARD-3, CallHome and the pooled author row are unverified.'))
    print(json.dumps(paired,indent=2))


if __name__=='__main__':
    main()
