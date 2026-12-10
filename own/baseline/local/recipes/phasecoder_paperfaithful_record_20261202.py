"""Build evidence/inputs/phasecoder-paperfaithful-20261202.json and research_baseline/paper_faithful/phasecoder_20261202.csv
from the outputs of recipes/phasecoder_paperfaithful_20261202.py (metrics.json, params.json, run receipts) and the official
re-search (official-search-20261202.json). Pure standard library; run with python3 -I -B.

Registration: PROTOCOL.md "Registered 2026-12-02 01:59 KST: PhaseCoder PAPER-FAITHFUL evaluation of the public 6M encoder,
RAW and GAIN conditions (before any run of it)". The paper values below are transcribed from arXiv 2601.21124v2
(example_paper.tex): Table 1 L331-333, Sec. 4.1 L364, Table 2 L379-392, Table 3 L423-501, Appendix mic table L1126-1131,
model configurations L1147-1149, reasoning table L1166-1179.
"""
import csv
import datetime
import hashlib
import json
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
ART = (PKG / '.artifacts').resolve()
OUT = ART / 'outputs/phasecoder-paperfaithful-20261202'
EVIDENCE = PKG / 'evidence/inputs/phasecoder-paperfaithful-20261202.json'
CSV_PATH = PKG / 'research_baseline/paper_faithful/phasecoder_20261202.csv'
COLUMNS = ['model', 'component', 'paper_table', 'paper_condition', 'dataset', 'split', 'metric', 'paper_value', 'ours_A',
           'ours_B', 'abs_diff_A', 'rel_diff_A_percent', 'track', 'status', 'official_checkpoint', 'official_dataset',
           'source_record']
REC_METRICS = '.artifacts/outputs/phasecoder-paperfaithful-20261202/metrics.json'
REC_PARAMS = '.artifacts/outputs/phasecoder-paperfaithful-20261202/params.json'
REC_EVID = 'evidence/inputs/phasecoder-paperfaithful-20261202.json'
PAPER_SRC = 'arXiv 2601.21124v2 example_paper.tex'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def kst():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))).isoformat(timespec='seconds')


def rnd(v, k=4):
    return None if v is None else round(float(v), k)


# ------------------------------------------------------------------------------------------- paper values
TABLE1 = {  # model -> dataset -> (MAE deg, Acc@10 %)
    '6M': {'RSL2019 dev': (4.33, 95.54), 'RSL2019 test': (11.63, 82.31), 'LOCATA Task 1+2': (7.44, 86.96)},
    '1.5M': {'RSL2019 dev': (22.12, 28.03), 'RSL2019 test': (27.77, 45.73), 'LOCATA Task 1+2': (12.87, 40.00)},
    'GI-DOAEnet': {'RSL2019 dev': (4.38, 98.35), 'RSL2019 test': (9.17, 85.96), 'LOCATA Task 1+2': (7.82, 82.48)}}
TABLE2 = [  # mics, model, mem MB, GFLOPs, GPU ms, CPU ms
    (2, 'PhaseCoder (6M)', 405, 8.50, 2.24, 6.181), (2, 'Spatial-AST (250 ms chunks)', 808, 70.30, 2.96, 10.08),
    (2, 'Spatial-AST (10 s global)', 425, 34.14, 3.13, 10.43), (2, 'GI-DOAEnet', 702, 2.65, 12.54, 17.84),
    (4, 'PhaseCoder (6M)', 805, 16.87, 3.68, 6.58), (4, 'GI-DOAEnet', 1021, 4.65, 16.62, 18.44),
    (8, 'PhaseCoder (6M)', 1606, 33.60, 7.26, 9.47), (8, 'GI-DOAEnet', 1695, 8.67, 15.82, 19.16)]
T3_COLS = ['Task1 azimuth MAE deg', 'Task1 elevation MAE deg', 'Task1 distance MAE m', 'Task2 reasoning accuracy %',
           'Task3 WER mean %', 'Task3 WER median %', 'Task3 azimuth MAE deg', 'Task3 elevation MAE deg', 'Task3 distance MAE m',
           'Task4 targeted accuracy %', 'Task4 WER mean %', 'Task4 WER median %']
N = None
TABLE3 = {
    'Synthetic': {
        'Gemma SFT (ours)': [4.75, 3.15, 0.75, 76.76, 10.63, 0.0, 5.25, 3.32, 0.73, 44.92, 8.77, 0.0],
        'PhaseCoder': [3.08, 2.05, 0.71, N, N, N, 3.09, 2.05, 0.71, N, N, N],
        'Gemma (2-stage)': [55.32, 37.13, 0.81, 57.61, 60.42, 85.71, 55.20, 33.51, 0.85, 35.74, 48.49, 54.17],
        'Gemma (Baseline)': [74.28, 83.87, 1.45, 48.44, 6.40, 0.0, 89.38, 38.25, 1.48, 39.65, 23.71, 8.33],
        'Gemini (Baseline)': [91.83, 36.37, 1.44, 47.85, 8.91, 0.0, 89.85, 37.12, 1.49, 40.63, 5.20, 0.0]},
    'RSL2019': {
        'Gemma SFT (ours)': [11.92, 8.68, 1.28, 73.83, 51.80, 42.86, 20.11, 10.05, 1.51, 52.73, 48.41, 42.86],
        'PhaseCoder': [5.53, 4.22, 1.05, N, N, N, 5.53, 4.22, 1.05, N, N, N],
        'Gemma (2-stage)': [54.26, 57.76, 1.12, 0.88, 36.50, 100.0, 36.49, 16.98, 0.86, 34.18, 70.23, 57.14],
        'Gemma (Baseline)': [91.65, 66.18, 1.05, 53.91, 30.55, 16.67, 90.09, 13.47, 1.32, 38.09, 42.90, 35.41],
        'Gemini (Baseline)': [91.06, 14.60, 1.16, 47.85, 29.96, 16.67, 87.54, 14.16, 1.31, 31.45, 27.50, 16.67]},
    'All': {'Random Chance': [90.00, 60.00, 2.00, 50.00, 100.0, 100.0, 90.00, 60.00, 2.00, 33.00, 100.0, 100.0]}}
MICS_TABLE = {3: (80.24, 33.31, 1.13, 14.6, 10.6), 4: (10.27, 6.41, 0.76, 85.7, 65.7), 5: (5.67, 3.62, 0.75, 93.4, 76.3),
              6: (4.15, 2.62, 0.73, 95.7, 98.0), 7: (3.34, 2.18, 0.72, 96.8, 98.7), 8: (3.03, 2.07, 0.71, 97.1, 98.7)}
MICS_COLS = ['azimuth MAE deg', 'elevation MAE deg', 'distance MAE m', 'azimuth Acc@10 %', 'elevation Acc@10 %']
CONFIG_PARAMS = {'Small': 1.5e6, 'Medium': 6e6, 'Large': 34e6}
REASONING = [('Multi speaker azimuth (outside)', 72.41), ('Multi speaker azimuth (within)', 74.77),
             ('Multi speaker distance (closer)', 63.37), ('Multi speaker distance (further)', 66.67),
             ('Single speaker azimuth (back)', 81.55), ('Single speaker azimuth (front)', 79.41),
             ('Single speaker azimuth (left)', 82.52), ('Single speaker azimuth (right)', 85.44),
             ('Single speaker distance (closer)', 80.49), ('Single speaker distance (further)', 77.57),
             ('Overall accuracy', 76.76), ("Recall on 'Yes'", 79.88), ("Recall on 'No'", 73.63)]

NOT_RUN_15M = ('NOT_RUN: no official 1.5M checkpoint in any channel (re-search 2026-12-02); independent retraining not done '
               '(training data under-specified and the specified schedule does not fit today on the shared GPU; see evidence '
               'component 1.5M_spatial_encoder)')
NOT_RUN_GEMMA = ('NOT_RUN: LoRA adapter, spatial projector, BSA/ESA ids, QA datasets and scorers unreleased; gemma-3n-E4B-it '
                 'licence not accepted on this account (HF 403); paper trained on 1x H100 80 GB; see evidence component '
                 'gemma_spatial_audio_llm')


def get(d, *keys):
    for k in keys:
        if d is None:
            return None
        d = d.get(k)
    return d


def primary(metrics, label, dataset, cond, metric, reading='conditional', agg='recording_mean', thr='thr2of3', mode=0):
    key_metric = {('conditional', 'MAE'): 'conditional_MAE_deg', ('conditional', 'Acc10'): 'conditional_Acc10_percent',
                  ('overall', 'Acc10'): 'overall_Acc10_all_speech_percent', ('argmax37', 'MAE'): 'argmax37_all_speech_MAE_deg',
                  ('argmax37', 'Acc10'): 'argmax37_all_speech_Acc10_percent', ('model', 'MAE'): 'model_detected_MAE_deg',
                  ('model', 'Acc10'): 'model_detected_Acc10_percent', ('colab', 'MAE'): 'colab_grid_conditional_MAE_deg',
                  ('colab', 'Acc10'): 'colab_grid_conditional_Acc10_percent'}[(reading, metric)]
    m = metrics.get(label) or {}
    if dataset in ('LOCATA Task 1+2', 'LOCATA Task 3'):
        g = 'mean_dev_eval_t12' if dataset == 'LOCATA Task 1+2' else 'mean_dev_eval_t3'
        return get(m, 'locata', f'{thr}__{cond}', g, agg, key_metric)
    part = 'rsl_dev' if dataset == 'RSL2019 dev' else 'rsl_test'
    return get(m, part, f'mode{mode}__{thr}__{cond}', 'all', agg, key_metric)


def diff(ours, paper):
    if ours is None or paper is None:
        return None, None
    return rnd(ours - paper), (rnd(100.0 * (ours - paper) / paper) if paper else None)


def csv_rows(metrics, params):
    rows = []

    def add(**kw):
        r = {c: '' for c in COLUMNS}
        r.update({k: ('' if v is None else v) for k, v in kw.items()})
        rows.append(r)

    # Table 1 + Sec. 4.1, 6M: measured, two tracks
    for track, cond in (('PAPER_FAITHFUL_RAW', 'raw'), ('PAPER_FAITHFUL_GAIN', 'gain')):
        for ds, (pmae, pacc) in list(TABLE1['6M'].items()) + [('LOCATA Task 3', (9.85, None))]:
            for metric, pval in (('MAE', pmae), ('Acc10', pacc)):
                if pval is None:
                    continue
                a = primary(metrics, 'A', ds, cond, metric)
                b = primary(metrics, 'B', ds, cond, metric)
                ad, rd = diff(a, pval)
                cov = primary(metrics, 'A', ds, cond, 'Acc10', 'overall')
                rec = None
                m_a = metrics.get('A') or {}
                if ds.startswith('LOCATA'):
                    g = 'mean_dev_eval_t12' if ds == 'LOCATA Task 1+2' else 'mean_dev_eval_t3'
                    rec = get(m_a, 'locata', f'thr2of3__{cond}', g, 'recording_mean', 'detection_recall_percent')
                else:
                    part = 'rsl_dev' if ds == 'RSL2019 dev' else 'rsl_test'
                    rec = get(m_a, part, f'mode0__thr2of3__{cond}', 'all', 'recording_mean', 'detection_recall_percent')
                status = ('MEASURED (primary reading: speech frames with a direction, mean over recordings; localization '
                          f'coverage {rec:.1f} %, Acc@10 over all speech frames {cov:.1f} %)') if a is not None else 'NOT_RUN: run missing'
                split = {'RSL2019 dev': 'dev (complete archive population)', 'RSL2019 test': 'test (80)',
                         'LOCATA Task 1+2': 'mean of dev and eval', 'LOCATA Task 3': 'mean of dev and eval'}[ds]
                add(model='PhaseCoder', component='6M encoder', paper_table='Table 1' if ds != 'LOCATA Task 3' else 'Sec. 4.1 text',
                    paper_condition=('PhaseCoder-6M Medium, 250 ms non-overlapping frames where speech is detected' +
                                     (' (moving source)' if ds == 'LOCATA Task 3' else '')),
                    dataset=ds.split(' ')[0], split=f'{ds.split(" ", 1)[1]}; {split}' if ds.startswith('LOCATA') else split,
                    metric='MAE deg' if metric == 'MAE' else 'Acc@10 %', paper_value=pval, ours_A=rnd(a), ours_B=rnd(b),
                    abs_diff_A=ad, rel_diff_A_percent=rd, track=track,
                    status=status,
                    official_checkpoint='yes', official_dataset='yes', source_record=REC_METRICS)
    # Table 1, 1.5M and the cited comparator
    for ds, (pmae, pacc) in TABLE1['1.5M'].items():
        for metric, pval in (('MAE deg', pmae), ('Acc@10 %', pacc)):
            add(model='PhaseCoder', component='1.5M encoder', paper_table='Table 1', paper_condition='PhaseCoder-1.5M Small',
                dataset=ds.split(' ')[0], split=ds.split(' ', 1)[1], metric=metric, paper_value=pval, track='RETRAINED',
                status=NOT_RUN_15M, official_checkpoint='no', official_dataset='yes', source_record=REC_EVID)
    for ds, (pmae, pacc) in TABLE1['GI-DOAEnet'].items():
        for metric, pval in (('MAE deg', pmae), ('Acc@10 %', pacc)):
            add(model='GI-DOAEnet (cited comparator)', component='comparator (not a PhaseCoder component)', paper_table='Table 1',
                paper_condition='values copied by PhaseCoder from the GI-DOAEnet paper', dataset=ds.split(' ')[0],
                split=ds.split(' ', 1)[1], metric=metric, paper_value=pval, track='CITED_COMPARATOR',
                status='NOT_RUN: comparator row, outside the three PhaseCoder components', official_checkpoint='n/a',
                official_dataset='yes', source_record=REC_EVID)
    # Table 2 (compute)
    for mics, model, mem, gfl, gpu, cpu in TABLE2:
        for metric, pval in (('peak memory MB', mem), ('FLOPs G (fvcore, 10 s)', gfl), ('inference GPU ms (H100)', gpu),
                             ('inference CPU ms', cpu)):
            is_pc = model.startswith('PhaseCoder')
            add(model='PhaseCoder' if is_pc else model, component='6M encoder' if is_pc else 'comparator (not a PhaseCoder component)',
                paper_table='Table 2', paper_condition=f'{mics} microphones, 10 s sequence, torch.profiler/fvcore on 1x H100',
                dataset='-', split='-', metric=metric, paper_value=pval, track='COMPUTE',
                status=('NOT_RUN: needs the authors\' PyTorch/fvcore profiling port and an H100; XLA CPU FLOP counts of the '
                        'JAX model are given in params.json as a diagnostic only (different counter)') if is_pc else
                       'NOT_RUN: comparator row, outside the three PhaseCoder components',
                official_checkpoint='yes' if is_pc else 'n/a', official_dataset='-', source_record=REC_PARAMS if is_pc else REC_EVID)
    # Table 3 (LLM)
    for ds, block in TABLE3.items():
        for model, vals in block.items():
            for col, pval in zip(T3_COLS, vals):
                if pval is None:
                    continue
                if model == 'PhaseCoder':
                    comp, status, ck = '6M encoder', ('NOT_RUN: the authors\' synthetic and RSL2019 QA evaluation sets (512 '
                                                     'examples per task) are unpublished'), 'yes'
                elif model == 'Gemini (Baseline)':
                    comp, status, ck = 'external baseline (not a PhaseCoder component)', ('NOT_RUN: paid external service '
                                                                                          '(Gemini 3 Flash) and unpublished QA sets'), 'n/a'
                elif model == 'Random Chance':
                    comp, status, ck = 'analytic baseline', 'NOT_RUN: analytic value, no system to run', 'n/a'
                else:
                    comp, status, ck = 'Gemma system', NOT_RUN_GEMMA, 'no' if model == 'Gemma SFT (ours)' else 'base only'
                add(model='PhaseCoder' if model in ('Gemma SFT (ours)', 'PhaseCoder', 'Gemma (2-stage)') else model,
                    component=comp, paper_table='Table 3', paper_condition=model, dataset=ds,
                    split='512 generated QA examples per task (unpublished)', metric=col, paper_value=pval,
                    track='PAPER_FAITHFUL', status=status, official_checkpoint=ck,
                    official_dataset='no (QA sets unpublished)', source_record=REC_EVID)
    # Appendix: number of microphones
    for mics, vals in MICS_TABLE.items():
        for col, pval in zip(MICS_COLS, vals):
            add(model='PhaseCoder', component='6M encoder', paper_table='Appendix table (number of microphones)',
                paper_condition=f'{mics} microphones, unseen synthetic batch N=512, random geometry', dataset='Synthetic',
                split='authors\' held-out batch (unpublished)', metric=col, paper_value=pval, track='PAPER_FAITHFUL',
                status='NOT_RUN: the authors\' synthetic evaluation batch and its generator are unpublished',
                official_checkpoint='yes', official_dataset='no', source_record=REC_EVID)
    # Appendix: model configurations (parameter counts) - measured with the official model code
    for name, pval in CONFIG_PARAMS.items():
        ours = get(params, 'configs', name, 'parameters')
        ad, rd = diff(ours, pval)
        add(model='PhaseCoder', component={'Small': '1.5M encoder', 'Medium': '6M encoder', 'Large': 'Large encoder (not released)'}[name],
            paper_table='Appendix table (model configurations)', paper_condition=f'{name}: embed/heads/FF/blocks as printed',
            dataset='-', split='-', metric='parameters', paper_value=pval, ours_A=ours, ours_B='', abs_diff_A=ad,
            rel_diff_A_percent=rd, track='ARCHITECTURE_CHECK',
            status='MEASURED (official phasecoder_model.py at 7db2e47c with the printed hyper-parameters; parameter count only)',
            official_checkpoint='yes' if name == 'Medium' else 'no', official_dataset='-', source_record=REC_PARAMS)
    # Appendix: reasoning by question type
    for qt, pval in REASONING:
        add(model='PhaseCoder', component='Gemma system', paper_table='Appendix table (Task 2 by question type)',
            paper_condition='Gemma SFT, 1024 QA pairs', dataset='Synthetic', split='1024 QA pairs (unpublished)',
            metric=f'{qt} accuracy %', paper_value=pval, track='PAPER_FAITHFUL', status=NOT_RUN_GEMMA,
            official_checkpoint='no', official_dataset='no', source_record=REC_EVID)
    return rows


def readings(metrics):
    """Every registered reading next to the paper (primary and secondaries), A installation."""
    out = []
    for ds, (pmae, pacc) in list(TABLE1['6M'].items()) + [('LOCATA Task 3', (9.85, None))]:
        for cond in ('raw', 'gain'):
            for thr in ('thr2of3', 'thr50'):
                for mode in ((0, 1, 2, 3) if ds.startswith('RSL') else (0,)):
                    for agg in ('recording_mean', 'pooled'):
                        for reading in ('conditional', 'overall', 'argmax37', 'model', 'colab'):
                            for metric, pval in (('MAE', pmae), ('Acc10', pacc)):
                                if reading == 'overall' and metric == 'MAE':
                                    continue
                                v = primary(metrics, 'A', ds, cond, metric, reading, agg, thr, mode)
                                ad, _ = diff(v, pval)
                                out.append(dict(dataset=ds, condition=cond.upper(), threshold=thr,
                                                rsl_webrtc_mode=mode if ds.startswith('RSL') else None, aggregation=agg,
                                                reading=reading, metric=metric, ours=rnd(v), paper=pval, abs_diff=ad,
                                                primary=(thr == 'thr2of3' and mode == 0 and agg == 'recording_mean' and
                                                         reading == 'conditional')))
    return out


def detection_block(metrics, label='A'):
    """Detection, coverage, gain and clipping per dataset and condition (primary threshold/mode)."""
    m = metrics.get(label) or {}
    out = {}
    for cond in ('raw', 'gain'):
        lo = get(m, 'locata', f'thr2of3__{cond}') or {}
        out[f'LOCATA Task 1+2 / {cond.upper()}'] = dict(
            dev_recording_mean=get(lo, 'dev_t12', 'recording_mean'), eval_recording_mean=get(lo, 'eval_t12', 'recording_mean'),
            dev_pooled=get(lo, 'dev_t12', 'pooled'), eval_pooled=get(lo, 'eval_t12', 'pooled'),
            task1_pooled=get(lo, 'task1', 'pooled'), task2_pooled=get(lo, 'task2', 'pooled'),
            single_talker_pooled=get(lo, 'all_t12__single_talker', 'pooled'),
            overlap_2plus_pooled=get(lo, 'all_t12__overlap_2plus', 'pooled'),
            gain=get(lo, 'gain_t12'), clipped_samples=get(lo, 'clipped_samples_t12'))
        out[f'LOCATA Task 3 / {cond.upper()}'] = dict(
            dev_recording_mean=get(lo, 'dev_t3', 'recording_mean'), eval_recording_mean=get(lo, 'eval_t3', 'recording_mean'),
            pooled=get(lo, 'all_t3', 'pooled'), clipped_samples=get(lo, 'clipped_samples_t3'))
        for part, name in (('rsl_dev', 'RSL2019 dev'), ('rsl_test', 'RSL2019 test')):
            r = get(m, part, f'mode0__thr2of3__{cond}') or {}
            blk = dict(recording_mean=get(r, 'all', 'recording_mean'), pooled=get(r, 'all', 'pooled'), gain=get(r, 'gain'),
                       clipped_samples=get(r, 'clipped_samples'))
            if part == 'rsl_dev':
                for k in ('angle_mod10_0', 'angle_mod10_5', 'distance_100', 'distance_150'):
                    blk[k] = dict(recording_mean=get(r, k, 'recording_mean'), pooled=get(r, k, 'pooled'))
            else:
                for k in ('type1', 'type2', 'type3', 'type4'):
                    blk[k] = dict(recording_mean=get(r, k, 'recording_mean'), pooled=get(r, k, 'pooled'))
            out[f'{name} / {cond.upper()}'] = blk
    return out


def main():
    metrics = json.loads((OUT / 'metrics.json').read_text())
    params = json.loads((OUT / 'params.json').read_text())
    search = OUT / 'official-search-20261202.json'
    sdoc = json.loads(search.read_text())
    runs = {}
    for label in ('A', 'B'):
        for sub, f in (('locata', 'locata/recordings.json'), ('rsl', 'rsl/run.json')):
            p = OUT / label / f
            if p.exists():
                d = json.loads(p.read_text())
                runs[f'{label}/{sub}'] = dict(file=str(p), sha256=sha(p), receipt=d.get('receipt'), state_digest=d.get('state_digest'),
                                              unavailable=d.get('unavailable'), other_members=d.get('other_members'),
                                              dev_members=d.get('dev_members'), test_members=d.get('test_members'),
                                              seconds=d.get('seconds'))
    rows = csv_rows(metrics, params)
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CSV_PATH, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    proto = (PKG / 'PROTOCOL.md').read_text().splitlines()
    reg_line = next(i for i, l in enumerate(proto) if l.startswith('## Registered 2026-12-02 01:59 KST: PhaseCoder PAPER-FAITHFUL'))
    reg_end = next((i for i in range(reg_line + 1, len(proto)) if proto[i].startswith('## ')), len(proto))
    reg_text = '\n'.join(proto[reg_line:reg_end]).rstrip() + '\n'
    assessment = json.loads((OUT / 'assessment-components-2-3.json').read_text())
    prior = sorted(p.name for p in (ART / 'outputs').iterdir()
                   if p.name.startswith(('phase-locata', 'phase-rsl', 'phase-task3', 'phase-published', 'phasecoder-trackb',
                                         'phasecoder-validity', 'phasecoder-research')))
    doc = dict(
        record='PhaseCoder PAPER-FAITHFUL / IMPLEMENTATION tracks, 2026-12-02 (user directive)', written_kst=kst(),
        registration=dict(heading=proto[reg_line], protocol_line=reg_line + 1, block_sha256=hashlib.sha256(reg_text.encode()).hexdigest()),
        label='paper-faithful conditions, our selection rule; never a Strict PASS (evaluation lists and speech-frame rule unpublished)',
        official_search=dict(file='.artifacts/outputs/phasecoder-paperfaithful-20261202/official-search-20261202.json',
                             sha256=sha(search), new_assets=sdoc.get('new_assets'), summary=sdoc.get('summary'),
                             channels_checked=len(sdoc.get('channels', [])), findings=len(sdoc.get('findings', []))),
        whole_system=dict(status='INCOMPLETE', reason='Only component 1 (public 6M encoder) is complete; the 1.5M encoder '
                          'and the Gemma spatial audio LLM are incomplete (no released weights; not retrainable today). The '
                          'full PhaseCoder system is never reported as complete.'),
        components={
            '6M_spatial_encoder': dict(
                status='COMPONENT COMPLETE',
                meaning='All Table 1 (and Sec. 4.1 Task 3) conditions run with the released checkpoint under the registered '
                        'rule, RAW and GAIN separately, installations A and B; the system as a whole is not complete.',
                paper_faithful=dict(
                    RAW=dict(value=True, reason='Released checkpoint and code unmodified; 16 kHz, 4000-sample (33-frame) '
                             'non-overlapping frames; official 38-way decoding with the Appendix-B grid; microphones and order '
                             'as the paper states; full public splits; unit full-scale amplitude. Items the paper does not '
                             'publish (recording lists, speech-frame rule, averaging, multi-source scoring, grid origin, RSL '
                             '0-degree reference) are filled by the registered rule, so this is paper-faithful in conditions '
                             'but not the authors\' protocol.'),
                    GAIN=dict(value=False, reason='The frozen causal common gain (research condition, frozen 2026-11-30 '
                              '23:21) is not in the paper; reported separately, never as the paper\'s condition.')),
                metrics_vs_paper=[r for r in rows if r['component'] == '6M encoder' and r['status'].startswith('MEASURED')],
                all_readings=readings(metrics),
                detection_gain_clipping=detection_block(metrics),
                ab_equality=metrics.get('ab_equality'),
                runs=runs,
                commands=[
                    'bash recipes/phasecoder_paperfaithful_fetch_20261202.sh   # RSL2019 archive, MD5+SHA-256 verified',
                    'cd own/baseline && export CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu OMP_NUM_THREADS=4',
                    'nice -n 10 taskset -c 12-15 .artifacts/env/phasecoder/bin/python -I -B recipes/phasecoder_paperfaithful_20261202.py infer-locata --label A',
                    'nice -n 10 taskset -c 12-15 .artifacts/env/phasecoder-independent/bin/python -I -B recipes/phasecoder_paperfaithful_20261202.py infer-locata --label B',
                    '.artifacts/env/phasecoder/bin/python -I -B recipes/phasecoder_paperfaithful_20261202.py infer-rsl --label A   (B likewise with env/phasecoder-independent)',
                    '.artifacts/env/phasecoder/bin/python -I -B recipes/phasecoder_paperfaithful_20261202.py score',
                    '.artifacts/env/phasecoder/bin/python -I -B recipes/phasecoder_paperfaithful_20261202.py params',
                    'python3 -I -B recipes/phasecoder_paperfaithful_record_20261202.py'],
                runner_sha256=sha(PKG / 'recipes/phasecoder_paperfaithful_20261202.py'),
                deviations=[
                    'Speech-frame rule, recording lists, averaging and multi-source scoring are unpublished: registered rule '
                    '(GI-DOAEnet 2/3 activity threshold, official LOCATA VAD, WebRTC mode 0 on RSL, recording mean, nearest '
                    'active source).',
                    'LOCATA Task 2: all 15 public NAO recordings used; the paper reports 14 (which one it omitted is unknown).',
                    'RSL2019 dev: the complete archive population (25,920 speech members, 25,919 four-channel) instead of the '
                    'paper\'s unpublished 26,199-recording roster.',
                    'Azimuth grid origin -180 deg is inferred from Appendix B (endpoint-inclusive grid, signed atan2); the colab '
                    'grid is reported as a diagnostic only.',
                    'RSL2019 0-degree reference: the dataset authors\' axes (not stated by PhaseCoder).',
                    'GAIN condition is a research addition (not in the paper).',
                    'Implementation incident (corrected before reporting): RSL run 1 (finished 04:16 KST) accepted only '
                    '4-channel dev files and so left out 8 six-channel dev members, contrary to registered items 3 and 6 '
                    '(6-channel ReSpeaker files -> channels 1-4; only the stereo member unscorable). The runner was fixed '
                    '(no setting changed) and RSL was re-run in both installations; run 1 is kept unchanged in '
                    '.artifacts/outputs/phasecoder-paperfaithful-20261202/{A,B}/rsl-run1-6ch-dev-excluded and '
                    'metrics-run1-6ch-dev-excluded.json.'],
                checks=dict(
                    scorer_crosscheck='.artifacts/outputs/phasecoder-paperfaithful-20261202/crosscheck-frame-metrics.{py,txt}: '
                                      'the vectorised scorer equals the reviewed recipes/phasecoder_validity_20261130.py '
                                      'frame_metrics (50 % rule) exactly on LOCATA eval Task 1+2 and Task 3, both conditions.',
                    rsl_code_path_smoke_test='Before the full RSL run the code path was exercised on a scratch archive with '
                                             'one dev file (RSL_100_0_F001_16.wav) and one test file (test_100_20_t2.wav, '
                                             'rebuilt bit-exactly from the local FLAC + RIFF header, SHA-256 equal to the '
                                             'archive member); outputs in the session scratchpad only.',
                    ab_installations='Installation A (env/phasecoder) and B (env/phasecoder-independent): posteriors '
                                     'bit-identical on every frame (ab_equality).'),
                seen_before=dict(
                    statement='Nothing in this evaluation is a holdout. Every recording was processed before 2026-12-02.',
                    LOCATA_task1_task2='dev and eval: Track B (2026-11-30, 35-frame input), validity study (2026-11-30), research '
                                       'configuration on dev, 11-26 diagnostics (phase-locata*).',
                    LOCATA_task3='dev and eval: 11-26 diagnostics (phase-locata-moving*, phase-task3-*), research configuration '
                                 '(dev) and holdout (eval Task 3, 2026-11-30).',
                    RSL2019_dev='complete population at 4000-sample framing, unit-scale and cast PCM, these axes, WebRTC modes '
                                '0-3 (phase-rsl-dev-*, 11-26..11-28).',
                    RSL2019_test='all 80 recordings, unit-scale and cast PCM, both axes, WebRTC modes 0-3 (phase-rsl*, '
                                 '11-26..11-28).',
                    prior_output_directories=prior)),
            '1.5M_spatial_encoder': assessment['1.5M_spatial_encoder'],
            'gemma_spatial_audio_llm': assessment['gemma_spatial_audio_llm']},
        csv=dict(file=str(CSV_PATH.relative_to(PKG)), rows=len(rows), sha256=sha(CSV_PATH)),
        params=dict(file=REC_PARAMS, sha256=sha(OUT / 'params.json'), configs={k: v.get('parameters') for k, v in params['configs'].items()}),
        metrics=dict(file=REC_METRICS, sha256=sha(OUT / 'metrics.json')),
        strict_status='unchanged: the 7 PhaseCoder Strict conditions stay BLOCKED (evaluation lists, speech-frame rule, 1.5M '
                      'checkpoint unpublished). This record never changes master_evaluation.csv.')
    EVIDENCE.write_text(json.dumps(doc, indent=1, default=float) + '\n')
    print('wrote', EVIDENCE, 'and', CSV_PATH, len(rows), 'rows')


if __name__ == '__main__':
    main()
