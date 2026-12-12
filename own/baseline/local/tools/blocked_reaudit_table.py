"""Re-audit of the conditions that need something we do not have (2026-11-28), one row per condition.

    python3 tools/blocked_reaudit_table.py

Classes: U truly unpublished, L licence purchase or approval, P public but previously not found, N public and identified
but not yet downloaded or built, D official documentation insufficient, R regenerable with public code.
Each row names the exact files and the user action; the proof is in the evidence file of the row.
Writes evidence/blocked-reaudit-20261128.csv for every non-passing condition whose audit type is F (or that this
re-audit reclassified), using evidence/audit-classification-20261128.csv as the roster.
"""
import csv
from collections import Counter
from pathlib import Path

base = Path(__file__).resolve().parents[1]
E = 'evidence/inputs/'
LDC_CALLHOME = ('L', 'LDC2001S97 (NIST 2000 SRE): the 250 <id>.sph of the CALLHOME part 2 list', 'order LDC2001S97 through an LDC account (non-member fee shown after login; free for 2001 members)')
LDC_DIHARD3 = ('L', 'LDC2022S14 DIHARD III eval: data/flac/DH_EVAL_0001-0259.flac, data/rttm, data/uem_scoring/full/all.uem', 'order LDC2022S14 (the free evaluation licence has ended)')
RULES = [  # model, dataset prefix, condition substring, classes, exact files, user action, evidence
    ('community', 'MSDWild', '', 'U,D', "authors' per-file Community-1 output (MSDWILD.SpeakerDiarization.Benchmark.test .rttm/.eval; published only for 3.1)", 'ask the pyannote authors; nothing to buy', E+'blocked-reaudit-community-diarizen.json'),
    ('community', 'AVA-AVD', '', 'R', '18 public AVA videos (s3://ava-dataset/trainval), cut with ffmpeg -i <video> -ss T -t 300 -ac 1 -ar 16000; verified on 9 excerpts against the published posteriors', 'none: regeneration in progress', E+'blocked-reaudit-community-diarizen.json'),
    ('community', 'CALLHOME', '', *LDC_CALLHOME, E+'blocked-reaudit-community-diarizen.json'),
    ('community', 'DIHARD', '', *LDC_DIHARD3, E+'blocked-reaudit-community-diarizen.json'),
    ('community', 'Ego4D', '', 'L', 'Ego4D v1: 50 clips v1/clips/<uid>.mp4 and v1/annotations/av_val.json', 'sign the Ego4D licence form (AWS keys after about 48 h), then ego4d.cli --datasets clips annotations --video_uid_file clips_val.txt', E+'blocked-reaudit-community-diarizen.json'),
    ('community', 'REPERE', '', 'L,D', 'ELRA-E0044 (ISLRN 360-758-359-485-0): audio of the 61 test programmes (public plugin lists 62)', 'order from ELRA (300 EUR member academic, 2,000 EUR non-member academic)', E+'blocked-reaudit-community-diarizen.json'),
    ('diarizen', 'DIHARD', '', *LDC_DIHARD3, E+'blocked-reaudit-community-diarizen.json'),
    ('diarizen', 'AISHELL-4', '2-speaker', 'U,D', "authors' 20 mono WAVs (or their SHA-256): the README's sox -c 1 dithers from a clock seed", 'ask the DiariZen authors', E+'blocked-reaudit-community-diarizen.json'),
    ('nemotron', 'DIHARD', '', *LDC_DIHARD3, E+'blocked-reaudit-nemotron.json'),
    ('nemotron', 'CALLHOME', '', *LDC_CALLHOME, E+'blocked-reaudit-nemotron.json'),
    ('nemotron', 'NOTSOFAR1 MHM', '', 'U,D', "NVIDIA's headset-mix script or mix hashes per device record (the card's odd counts exclude one mix per meeting)", 'ask NVIDIA (model discussion)', E+'nemotron-speaker-count-first-divergence.json'),
    ('nemotron', 'AliMeeting Test Near', '', 'U,D', "NVIDIA's headset-mix definition for AliMeeting Test Near (20 recordings)", 'ask NVIDIA (model discussion)', E+'nemotron-speaker-count-first-divergence.json'),
    ('lseend', 'CALLHOME', '', *LDC_CALLHOME, E+'blocked-reaudit-lseend.json'),
    ('lseend', 'DIHARD II', '', 'L,D', 'LDC2022S06 ($300) + LDC2022S07 ($50, SEEDLingS agreement): 194 single-channel FLAC, rttm, sad, uem; the 8 kHz conversion is undefined', 'order both from LDC', E+'blocked-reaudit-lseend.json'),
    ('lseend', 'DIHARD III', '', 'L,D', 'LDC2022S14 ($300, reduced $150); the 8 kHz conversion is undefined', 'order LDC2022S14', E+'blocked-reaudit-lseend.json'),
    ('lseend', 'Sim', '', 'L,D,U', "13 LDC source corpora (LDC98S75, LDC99S79, LDC2002S06, LDC2001S13, LDC2004S07, LDC2006S44, LDC2011S01, LDC2011S04, LDC2011S09, LDC2011S10, LDC2012S01, LDC2011S05, LDC2011S08; list total $33,000) and the authors' swb_sre_ts_ns<k>_beta<b>_500 lists (the public generator makes only tr/cv for 1-4 speakers)", 'obtain the corpora and ask the authors for the eight test lists or split script and seed', E+'blocked-reaudit-lseend.json'),
    ('lseend', 'AMI dev', 'oracle SAD', 'D,U', "authors' 8 kHz AMI dev files or resampling command (2 frames over the tolerance)", 'ask in an FS-EEND issue', E+'blocked-reaudit-lseend.json'),
    ('dixtral', 'NSF-QA', 'summary', 'D,U', 'ROUGE-L implementation, stemming and the rule for the five repeated prompts', 'ask the Dixtral authors', E+'blocked-reaudit-dixtral.json'),
    ('dixtral', 'NSF-QA', '', 'U,D', 'Gemini judge prompt and accuracy script announced for popcornell/NSF-QA (absent in all 4 revisions); a paid Gemini key', 'ask the authors to publish them', E+'blocked-reaudit-dixtral.json'),
    ('dixtral', 'NOTSOFAR', '', 'P,U', "paper-period decode profile public on TS-ASR-Whisper branch dixtral (dec_gt.yaml: 2000 tokens, batch 4, LoRA checkpoint-18000); unmerged adapter_model.safetensors / non_peft_params.safetensors unpublished", 'none for the control; ask the authors for the unmerged checkpoint', E+'blocked-reaudit-dixtral.json'),
    ('dixtral', 'AMI SDM', '', 'U,D', "authors' ami-sdm_cutset_test_5min.jsonl.gz (never published; the released config's _300s cutset is regenerated)", 'ask the authors whether _5min equals the chunker output', E+'blocked-reaudit-dixtral.json'),
    ('dixtral', 'Mixer 6', '', 'L,R,D', 'LDC2025S07 (CHiME-8 Mixer 6, base LDC2013S03); chime-utils dgen/lhotse-prep then select_channel 4', 'request through an LDC account', E+'blocked-reaudit-dixtral.json'),
    ('moss', 'AISHELL-4', '', 'N,P,D', 'earlier public weights at HF revision 6fd616513b96 (sha256 5b591a5d..., 1.8 GB); Table 2 checkpoint, CER variant and input of record undocumented', 'none for the test (downloading); ask the authors which checkpoint gave Table 2', E+'blocked-reaudit-moss.json'),
    ('moss', 'Podcast', '', 'N,P,D,U', 'earlier public weights (revision 6fd616513b96); corrected "next version" weights unpublished', 'none for the test; ask the authors', E+'blocked-reaudit-moss.json'),
    ('moss', 'Movies', '', 'P,N,D', "contributor's evaluation in sglang-omni PR 942 (movies800, default prompt, server defaults); prompt, budget and reference release of Table 2 undocumented", 'decide whether the contributor command is the protocol of record', E+'blocked-reaudit-moss.json'),
    ('moss', 'AliMeeting', '', 'D,N,P', 'split, channel, prompt and references stated nowhere; if Eval: OpenSLR SLR119 Eval_Ali.tar.gz (3.67 GB, free)', 'ask the authors', E+'blocked-reaudit-moss.json'),
    ('spatex', '', 'fixed-array training', 'U,D', "tac_deftan2_mimo_tse/mctatt_logit_mean_fixed4_3090/97.pt and the authors' data/Testset/seg_2s/1_4ch_fixed", 'ask the SPATEX authors', E+'blocked-reaudit-spatex-phasecoder.json'),
    ('spatex', '', '9–10', 'U,D', 'the 9- and 10-microphone subsets and their builder configuration', 'ask the SPATEX authors', E+'blocked-reaudit-spatex-phasecoder.json'),
    ('spatex', '', '', 'U,D', "data/Testset/seg_2s/{1_4ch_fixed,3_var_match,4_var_unmatch} (mixture, target, meta) or their SHA-256 and meta; regeneration not provable (0/500 per-scene values equal)", 'ask the SPATEX authors', E+'blocked-reaudit-spatex-phasecoder.json'),
    ('phasecoder', '', '1.5M', 'U,D', 'the 1.5M checkpoint (only checkpoints/v1 is released)', 'ask the PhaseCoder authors', E+'blocked-reaudit-spatex-phasecoder.json'),
    ('phasecoder', '', '', 'D,U', 'evaluated recording lists (RSL dev 26,199; LOCATA task-2 14 IDs, task-3 list), per-frame speech detector, multi-source and averaging rules', 'ask the PhaseCoder authors (issue or e-mail)', E+'blocked-reaudit-spatex-phasecoder.json'),
    ('arraydps', 'SMS-WSJ', '', 'L,R', 'WSJ0 (LDC93S6A or LDC93S6B) for the public sms_wsj generator', 'order WSJ0 from LDC (ArrayDPS stays last priority)', E+'audit-official-vs-pipeline-diarizen-arraydps.json'),
]
rows = []
with (base/'evidence/audit-classification-20261128.csv').open() as stream:
    for r in csv.DictReader(stream):
        rule = next((x for x in RULES if r['model'] == x[0] and r['dataset'].startswith(x[1]) and x[2] in r['condition']), None)
        if r['primary'] != 'F' and r['secondary'] != 'F' and rule is None:
            continue
        if rule is None:
            raise SystemExit(f'no re-audit row for {r["condition_id"]} {r["dataset"]} {r["condition"]}')
        rows.append(dict(condition_id=r['condition_id'], model=r['model'], dataset=r['dataset'], condition=r['condition'],
                         audit_primary=r['primary'], classes=rule[3], exact_files=rule[4], user_action=rule[5], evidence=rule[6]))
target = base/'evidence/blocked-reaudit-20261128.csv'
with target.open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
first = Counter(r['classes'].split(',')[0] for r in rows)
print(len(rows), 'rows; leading class', dict(sorted(first.items())))
print('any class', dict(sorted(Counter(c for r in rows for c in r['classes'].split(',')).items())))
for model in dict.fromkeys(r['model'] for r in rows):
    print(f'{model:11s}', dict(sorted(Counter(r['classes'] for r in rows if r['model'] == model).items())))
