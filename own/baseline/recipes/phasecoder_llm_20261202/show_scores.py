import json, sys
O = '/home/yereum/proj/multi-speaker/own/baseline/.artifacts/outputs/phasecoder-llm-20261202'
split = sys.argv[1]
A = json.load(open(f'{O}/eval/score-A-{split}.json'))
f = lambda v, d=2: '-' if v is None else f'{v:.{d}f}'
for c in ('baseline', 'sft'):
    if c not in A: continue
    d = A[c]; t1, t3 = d['T1']['primary'], d['T3']['primary']
    print(f'[{split} {c}] T1 az {f(t1["mae_az_deg"])} el {f(t1["mae_el_deg"])} dist {f(t1["mae_dist_m"],3)} cov {f(100*t1["coverage"],1)}% count_acc {f(100*t1["count_accuracy"],1)}% 0spk all-none {t1["zero_speaker_all_none"]}/{t1["zero_speaker_scenes"]} miss {t1["slot_misses"]} fa {t1["slot_false_alarms"]} | best-assign az {f(d["T1"]["best_assignment"]["mae_az_deg"])}')
    print(f'   T2 acc {f(d["T2"]["accuracy_pct"])} (yes {f(d["T2"]["recall_yes_pct"],1)} / no {f(d["T2"]["recall_no_pct"],1)}, not yes/no {d["T2"]["not_yes_no"]})')
    print(f'   T3 WER {f(d["T3"]["wer"]["wer_mean_pct"])} / {f(d["T3"]["wer"]["wer_median_pct"])} (n {d["T3"]["wer"]["n"]}, >3.0 {d["T3"]["wer"]["filtered_over_3"]}, formatted {d["T3"]["formatted_outputs"]}) loc az {f(t3["mae_az_deg"])} el {f(t3["mae_el_deg"])} dist {f(t3["mae_dist_m"],3)} cov {f(100*t3["coverage"],1)}% count {f(100*t3["count_accuracy"],1)}% 0spk {t3["zero_speaker_all_none"]}/{t3["zero_speaker_scenes"]}')
    print(f'   T4 acc {f(d["T4"]["accuracy_pct"])} none-target acc {f(d["T4"]["none_target_accuracy_pct"],1)} ({d["T4"]["none_targets"]}) WER {f(d["T4"]["wer"]["wer_mean_pct"])} / {f(d["T4"]["wer"]["wer_median_pct"])} (n {d["T4"]["wer"]["n"]}, >3.0 {d["T4"]["wer"]["filtered_over_3"]})')
    try:
        r = json.load(open(f'{O}/eval/{c}-{split}-run.json'))
        print(f'   run: wall {r["batched_wall_sec"]:.0f}s audio {r["audio_sec"]:.0f}s RTF batched {r["rtf_batched"]:.4f} single-stream {r["single_stream"]["rtf"]:.4f} ({r["single_stream"]["mean_sec"]:.2f}s/ex) peak {r["peak_vram_gib"]:.2f} GiB (reserved {r["peak_vram_reserved_gib"]:.2f})')
    except FileNotFoundError:
        pass
