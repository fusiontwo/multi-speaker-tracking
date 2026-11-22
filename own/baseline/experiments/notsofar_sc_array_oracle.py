"""Measure complementary activity recovery across two physical arrays and the released DCF stages."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from evaluation.intervals import by_speaker, duration, intersect
from evaluation.io import digest
from experiments.figures import plt, save as save_figure
from experiments.libricss_identity_recovery import align_to_initial
from experiments.notsofar_initializer_full import NSD, OUT as INITIAL, SC, SRC
from scripts.serial_experiments import save


OUT = Path('results/recovery_oracle/notsofar_sc_array')
ACTIONS = {'plaza_nsd': 'Plaza + NSD', 'rock_sc': 'Rockfall SC', 'rock_nsd': 'Rockfall + NSD'}


def read(path):
    return json.loads(path.read_text())


def load_device(key, receipt_sha):
    folder = SRC / key
    receipt = folder / 'complete.json'
    if digest(receipt) != receipt_sha:
        raise ValueError(f'Changed device receipt for {key}')
    info = read(receipt)
    for filename in ('metrics.json', 'profiles.json'):
        if digest(folder / filename) != info['files'][filename]:
            raise ValueError(f'Changed {filename} for {key}')
    return info, read(folder / 'profiles.json'), read(folder / 'metrics.json')[SC]


def grade_pair(turns, devices, receipts):
    plaza, rock = sorted(devices)
    if not plaza.endswith('/mc_plaza_0') or '/mc_rockfall_' not in rock:
        raise ValueError('Unknown device pair')
    primary, plaza_tracks, score = load_device(plaza, receipts[plaza])
    secondary, rock_tracks, secondary_score = load_device(rock, receipts[rock])
    if score['scored_uem'] != secondary_score['scored_uem']:
        raise ValueError('Different scoring regions across devices')
    span = [[0., min(primary['source_seconds'], secondary['source_seconds'])]]
    links, fixed = align_to_initial(plaza_tracks[SC], rock_tracks[SC], span, score['mapping'])
    levels = {}
    for action, stage in [('rock_sc', SC), ('rock_nsd', NSD)]:
        tracks = by_speaker(rock_tracks[stage], score['scored_uem'])
        levels[action] = {ref: tracks.get(slot, []) for slot, ref in fixed.items()}
    primary_turns = turns[turns.recording == primary['recording']].copy()
    secondary_turns = turns[turns.recording == secondary['recording']]
    if not primary_turns.utterance_id.is_unique or set(primary_turns.utterance_id) != set(secondary_turns.utterance_id):
        raise ValueError('Unpaired reference turns')
    primary_turns['other_device'] = secondary['recording']
    primary_turns['plaza_nsd'] = primary_turns.after_fixed_id
    for name, tracks in levels.items():
        coverages = []
        for row in primary_turns.itertuples():
            ref = intersect([[row.start, row.end]], score['scored_uem'])
            coverages.append(duration(intersect(ref, tracks.get(row.speaker, []))) / duration(ref))
        primary_turns[name] = coverages
    return primary_turns.drop(columns=['after_fixed_id','after_rematched','recovered','damaged']), dict(
        plaza=primary['recording'], rockfall=secondary['recording'], estimated_rock_to_plaza=links,
        fixed_plaza_evaluation_map=score['mapping'], composed_rock_evaluation_map=fixed)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source = INITIAL / 'summary.json'
    parent = read(source)
    roster = SRC / 'completion.json'
    if digest(roster) != parent['source_sha256'] or digest(INITIAL/'per_utterance.csv.gz') != parent['records_sha256']:
        raise ValueError('Different parent analysis')
    data = pd.read_csv(INITIAL/'per_utterance.csv.gz')
    receipts = read(roster)['receipts']
    roster_by_meeting = {}
    for key in receipts:
        roster_by_meeting.setdefault(key.split('/')[0], []).append(key)
    groups, mappings = [], {}
    for meeting, turns in data.groupby('session'):
        group, mappings[meeting] = grade_pair(turns, roster_by_meeting[meeting], receipts)
        groups.append(group)
    records = pd.concat(groups, ignore_index=True)
    if len(records) != parent['activity'][0]['reference_turns'] or not records.utterance_id.is_unique:
        raise ValueError('Missing or duplicated challenge turns')
    stats = []
    for name in ACTIONS:
        covered = records[name].ge(.5)
        records[name+'_recovers'] = records.first_miss & covered
        records[name+'_damages'] = records.first_covered & ~covered
    wins = records[[a+'_recovers' for a in ACTIONS]].copy()
    wins.columns = list(ACTIONS)
    for name in ACTIONS:
        stats.append(dict(action=name, recovered=int(wins[name].sum()), damaged=int(records[name+'_damages'].sum()),
                          uniquely_recovered=int((wins[name] & wins.sum(axis=1).eq(1)).sum())))
    records['oracle_recovers'] = wins.any(axis=1)
    cols = [n+'_recovers' for n in ACTIONS]
    counts = records.groupby('session')[[*cols,'oracle_recovers','first_miss']].sum().to_numpy()
    draws = np.random.default_rng(2026).integers(0,len(counts),(4000,len(counts)))
    resampled = counts[draws].sum(axis=1)
    gaps = (resampled[:,-2] - resampled[:,:len(cols)].max(axis=1)) / resampled[:,-1]
    oracle = int(records.oracle_recovers.sum())
    fixed = max(row['recovered'] for row in stats)
    matrix = OUT/'per_utterance.csv.gz'
    records.to_csv(matrix,index=False,compression={'method':'gzip','mtime':0})
    save(OUT/'identity_mappings.json', mappings)
    rows = pd.DataFrame(stats)
    fig, ax = plt.subplots(figsize=(5.4,2.7),layout='constrained')
    for y,row in enumerate(stats):
        ax.barh(y,row['recovered'],color='#427489',height=.47)
        ax.barh(y,row['uniquely_recovered'],color='#143c51',height=.47)
        ax.plot(row['damaged'],y,marker='x',color='#a84e2b',ms=7)
    ax.axvline(oracle,ls='--',lw=1,color='#3c5145',label='Per-turn oracle')
    ax.plot([],[],marker='x',ls='none',color='#a84e2b',label='Damaged')
    ax.set_yticks(range(len(ACTIONS)),ACTIONS.values());ax.invert_yaxis()
    ax.set_xlabel('Reference turns (count)');ax.grid(axis='x',alpha=.2)
    handles, labels = ax.get_legend_handles_labels()
    handles += [Patch(color='#427489'), Patch(color='#143c51')]
    fig.legend(handles, labels+['Recovered', 'Unique recovery'], loc='outside lower center', ncols=2,frameon=False,fontsize=8)
    name='notsofar_sc_array_complementarity'
    rows['oracle_recovered']=oracle
    save_figure(fig,name,'Activity recovery with the Plaza spectral clusters as a fixed initial speaker inventory. Rockfall clusters are matched to Plaza predictions using full-recording overlap without reference identities. Refining a cluster retains its enrollment identity. All methods use one original channel per array. A reference turn is initially missed below 5% coverage and recovered at 50% coverage. Damage counts previously covered turns that fall below 50%. The oracle can keep the initial prediction. Unique recovery is a subset of each recovered count.',rows)
    save(OUT/'summary.json',dict(meetings=len(counts),turns=len(records),missed=int(records.first_miss.sum()),
        initially_covered=int(records.first_covered.sum()),actions=stats,oracle=oracle,best_fixed=fixed,gap=oracle-fixed,
        gap_recall_CI95=np.quantile(gaps,[.025,.975]).tolist(),figure=name,records_sha256=digest(matrix),
        identity_sha256=digest(OUT/'identity_mappings.json'),parent_sha256=digest(source),code_sha256=digest(__file__),
        scope='Exploratory use of the established turn thresholds. Two independent physical array captures and two single-channel DCF processing stages. '
              'The evaluation anchors identity to Plaza SC; alternative recordings use predicted cluster overlap only. This whole-recording association permits no new speaker. '
              'The oracle uses reference turns after inference. Acquisition latency and lexical accuracy were not measured in this contrast.'))


if __name__ == '__main__':
    main()
