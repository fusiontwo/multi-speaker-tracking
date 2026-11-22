"""Independently verify coverage and checkpoint identity for the four-corpus census."""
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.io import digest, read_jsonl
from experiments.local_failure_strata import ROOT,TABLES
from scripts.serial_experiments import save


def main():
    receipt=json.loads((ROOT/'summary.json').read_text())
    config=json.loads((ROOT/'protocol.json').read_text())
    weights=config['model']
    manifest=Path('results/manifests/sessions.jsonl')
    if digest(manifest)!=config['manifest'] or digest('checkpoints/beyond_der_local_baseline/averaged.pt')!=weights:
        raise ValueError('Model or dataset manifest differs')
    for key in ('notsofar','libricss'):
        run=Path('results/metrics/beyond_der_local/baseline')/key/'protocol.json'
        if json.loads(run.read_text())['checkpoint_sha256']!=weights:raise ValueError('Original inference used different weights')
    mcorec=Path('results/metrics/mcorec_development_diarization/protocol.json')
    if json.loads(mcorec.read_text())['weights']['baseline']!=weights:raise ValueError('MCoRec control differs')
    files=pd.read_csv(ROOT/'recordings.csv')
    sources={}; units=0; assigned=0; labels=0; eligible=0
    for s in read_jsonl(manifest):
        if not s['utterances'] or not s['uem']:continue
        eligible+=1
        ids={u['utterance_id'] for u in s['utterances'] if any(min(u['end'],b)>max(u['start'],a) for a,b in s['uem'])}
        labels+=len(s['utterances'])
        folder=ROOT/s['dataset']/s['split']/s['session']
        meta=json.loads((folder/'complete.json').read_text())
        raw=folder/'turns.jsonl.gz'
        if digest(raw)!=meta['table_sha256']:raise ValueError(raw)
        drawn=set()
        with gzip.open(raw,'rt') as f:
            for line in f:
                v=json.loads(line); uid=v['utterance_id']
                if uid in drawn or (v['dataset'],v['session'],v['split'])!=(s['dataset'],s['session'],s['split']):
                    raise ValueError('Repeated or foreign utterance')
                drawn.add(uid)
                if not np.isclose(v['overlap_duration']/v['scored_duration'],v['overlap_ratio']) or v['utterance_level_miss']!=(v['mapped_activity_recall']<.05):
                    raise ValueError('Invalid time denominator or miss threshold')
                assigned+=int(v['prediction_status']=='scored')
        if drawn!=ids or len(drawn)!=meta['turns']:raise ValueError('Reference utterance ID set mismatch')
        src=meta['source']
        if src not in sources:sources[src]=digest(src)
        if sources[src]!=meta['source_sha256']:raise ValueError(src)
        units+=len(drawn)
    native=pd.read_csv(TABLES/'local_failure_performance.csv')
    if eligible!=len(files) or units!=assigned or units!=receipt['turns'] or native.turns.sum()!=units or labels-units!=receipt['excluded_outside_UEM']:
        raise ValueError('Incomplete measurement cohort')
    if not np.allclose(native.DER, native.MI+native.FA+native.CF):raise ValueError('DER components do not sum')
    save(ROOT/'validation.json',dict(recordings=eligible,original_turns=labels,scored_unique_turns=units,
        excluded_outside_UEM=labels-units,independent_id_set_check=True,frozen_weights_sha256=weights,
        raw_prediction_inputs_sha256=sources,worker_sha256=digest(__file__),protocol_sha256=digest(ROOT/'protocol.json'),
        source_table_sha256=digest(ROOT/'recordings.csv')))
    print('Verified',eligible,'recordings,',units,'unique scoreable utterances and',len(sources),'source files.')


if __name__=='__main__':main()
