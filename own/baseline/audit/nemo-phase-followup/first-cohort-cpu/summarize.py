"""Verify the paired receipts and summarize coverage and observed numerical differences."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results'
def read(path):
    return json.loads(path.read_bytes())

summary = {}
peak_rss = peak_cgroup = 0
for ch, count in [('sdm',12),('ihm',12),('ali-far',17),('ali-near',17)]:
    window, post = (read(RESULTS/f'{ch}-{mode}-cohort.json') for mode in ('window','posterior'))
    rows = [read(RESULTS/f'{ch}-full-{i:02}.json') for i in range(count)]
    ids = window['recordings']
    assert len(set(ids))==count and [r['recordings'][0] for r in rows]==ids==post['recordings']
    assert post['negative']['input']==window['negative']['input'] and post['positive']['input']==window['positive']['input']
    for r in [*rows,window,post]:
        peak_rss = max(peak_rss,r['rss_peak_bytes'])
        peak_cgroup = max(peak_cgroup,r['cgroup_peak_bytes'])
        assert r['seed']==1741 and r['cpu_affinity']==[8,9] and r['effective_eval_dither']==0
        assert r['original_lengths']==[rows[i]['sample_lengths'][0] for i in r['indices']]
        for key in ('positive','negative'):
            if key not in r:
                continue
            phase=r[key]
            assert all(phase['equals'].values())
            assert phase['runs']['official']['observed']==phase['runs']['lean']['observed']
    for r in rows:
        assert r['offset_samples']==0 and r['padded_samples']==r['full_card_padded_samples']
        assert r['sample_lengths']==r['original_lengths']
    for r in (window,post):
        assert r['positive']['input']['rows'][ids[0]] != r['negative']['input']['rows'][ids[0]]
        assert all(r['positive']['input']['rows'][u]==r['negative']['input']['rows'][u] for u in ids[1:])
        for stage in ('complex_stft','mel_fp32'):
            assert r['changed_rows_negative_vs_clean'][stage]==[ids[0]]
    assert window['changed_rows_negative_vs_clean']['mel_bf16']==[ids[0]]
    summary[ch]=dict(full_duration_row_partitions=count,
        unique_recordings=ids,
        sum_valid_mel_frames=sum(r['positive']['runs']['official']['observed']['feature_lengths'][0] for r in rows),
        full_row_padded_samples=rows[0]['padded_samples'],window_start_s=window['offset_samples']/16000,
        window_width_s=window['padded_samples']/16000, window_actual_lengths_s=[n/16000 for n in window['sample_lengths']],
        feature_negative_changed_rows=window['changed_rows_negative_vs_clean'],
        posterior_negative_changed_rows=post['changed_rows_negative_vs_clean']['posteriors'],
        targeted_posterior_difference=post['target_row_posterior_delta'])
out=dict(channels=summary,full_duration_row_partitions=sum(c['full_duration_row_partitions'] for c in summary.values()),
         unique_meetings=len(set.union(*(set(c['unique_recordings']) for c in summary.values()))),
         full_duration_valid_mel_frames=sum(c['sum_valid_mel_frames'] for c in summary.values()),
         peak_completed_worker_rss_gib=peak_rss/2**30,peak_completed_worker_cgroup_gib=peak_cgroup/2**30,
         memory_limit_gib=4.5,threads=2,device='CPU',full_card_batch_comparison=False)
print(json.dumps(out,indent=2))
