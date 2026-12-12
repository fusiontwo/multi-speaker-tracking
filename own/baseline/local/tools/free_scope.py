"""The zero-cost official evaluation scope (fixed 2026-11-28 14:45 KST; PROTOCOL.md "Zero-cost official scope").

    python3 tools/free_scope.py

Every one of the 149 conditions keeps its row.  Each gets the class of the asset that decides it and a scope:
  IN                 all needed assets are free: public and present (PUBLIC), regenerated exactly with a public generator
                     (REGENERATED), or free after an approval the user must request (FREE-APPROVAL)
  IN-INDEPENDENT     free, but the authors' evaluation inputs are unpublished, so only an independent reproduction is
                     possible unless identity is proven later (SPATEX scenes)
  OUT-PAID           needs a paid licence or a paid service
  OUT-UNPUBLISHED    needs an asset the authors never released
  OUT-USER           model excluded from the mandatory set by the user (MOSS, ArrayDPS)
Failures, environment differences and compute cost never move a condition out of scope.
Writes evidence/free-scope-20261128.csv and prints the counts with the current Strict PASS state.
"""
import csv
from collections import Counter
from pathlib import Path

base = Path(__file__).resolve().parents[1]
TIER = {'community': 'mandatory', 'diarizen': 'mandatory', 'nemotron': 'mandatory', 'dicow': 'mandatory', 'lseend': 'mandatory',
        'dixtral': 'additional', 'spatex': 'additional', 'phasecoder': 'additional', 'moss': 'excluded', 'arraydps': 'excluded'}
RULES = [  # model, dataset prefix, condition substring, asset class, scope, reason
    ('moss', '', '', 'USER', 'OUT-USER', 'excluded from the mandatory set by the user on 2026-11-28; results and code kept'),
    ('arraydps', '', '', 'USER', 'OUT-USER', 'excluded from the mandatory set by the user on 2026-11-28; results and code kept'),
    ('community', 'CALLHOME', '', 'PAID', 'OUT-PAID', 'LDC2001S97 audio'),
    ('community', 'DIHARD', '', 'PAID', 'OUT-PAID', 'LDC2022S14 audio'),
    ('community', 'REPERE', '', 'PAID', 'OUT-PAID', 'ELRA-E0044 audio'),
    ('community', 'Ego4D', '', 'FREE-APPROVAL', 'IN', 'Ego4D v1 clips and av_val.json: free licence, the user must sign the Ego4D agreement'),
    ('community', 'AVA-AVD', '', 'REGENERATED', 'IN', 'excerpts cut from the public AVA videos; 54/54 equal the authors\' published posteriors'),
    ('diarizen', 'DIHARD', '', 'PAID', 'OUT-PAID', 'LDC2022S14 audio'),
    ('nemotron', 'DIHARD', '', 'PAID', 'OUT-PAID', 'LDC2022S14 audio'),
    ('nemotron', 'CALLHOME', '', 'PAID', 'OUT-PAID', 'LDC2001S97 audio'),
    ('lseend', 'CALLHOME', '', 'PAID', 'OUT-PAID', 'LDC2001S97 audio'),
    ('lseend', 'DIHARD', '', 'PAID', 'OUT-PAID', 'LDC2022S06/S07/S14 audio'),
    ('lseend', 'Sim', '', 'PAID', 'OUT-PAID', 'Switchboard/SRE source corpora (13 LDC catalogues) and the authors\' unpublished 500-mixture lists'),
    ('dixtral', 'Mixer 6', '', 'PAID', 'OUT-PAID', 'LDC2025S07 audio'),
    ('dixtral', 'NSF-QA', 'summary', 'PUBLIC', 'IN', 'NSF-QA audio and annotations public; ROUGE-L implementation undocumented'),
    ('dixtral', 'NSF-QA', '', 'PAID', 'OUT-PAID', 'scored by a Gemini judge (paid API) whose prompt and accuracy script are unpublished'),
    ('spatex', '', 'fixed-array training', 'UNPUBLISHED', 'OUT-UNPUBLISHED', 'fixed-array checkpoint 97.pt not released'),
    ('spatex', '', '9–10', 'UNPUBLISHED', 'OUT-UNPUBLISHED', '9- and 10-microphone sets and their builder not released'),
    ('spatex', '', '', 'PUBLIC', 'IN-INDEPENDENT', 'released epoch-85 checkpoint, public LibriSpeech and builder; the authors\' saved scenes are unpublished'),
    ('phasecoder', '', '1.5M', 'UNPUBLISHED', 'OUT-UNPUBLISHED', '1.5M checkpoint not released'),
    ('phasecoder', '', '', 'PUBLIC', 'IN', 'released 6M checkpoint and public RSL2019/LOCATA; recording lists and speech-frame rule undocumented'),
    ('', '', '', 'PUBLIC', 'IN', 'public data, released checkpoint and official code'),
]
rows = []
with (base/'evidence/status-levels.csv').open() as stream:
    for r in csv.DictReader(stream):
        rule = next(x for x in RULES if (not x[0] or r['model'] == x[0]) and r['dataset'].startswith(x[1]) and x[2] in r['condition'])
        rows.append(dict(condition_id=r['condition_id'], model=r['model'], tier=TIER[r['model']], dataset=r['dataset'],
                         condition=r['condition'], asset_class=rule[3], scope=rule[4], reason=rule[5],
                         strict_status=r['strict_status']))
with (base/'evidence/free-scope-20261128.csv').open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
inside = [r for r in rows if r['scope'].startswith('IN')]
print('all conditions', len(rows), '| strict', sum(r['strict_status'] == 'PASS' for r in rows))
print('scope', dict(sorted(Counter(r['scope'] for r in rows).items())))
print(f"free scope {len(inside)} | strict {sum(r['strict_status'] == 'PASS' for r in inside)}")
for model in TIER:
    mine = [r for r in inside if r['model'] == model]
    if mine:
        print(f"  {model:11s} {TIER[model]:10s} strict {sum(r['strict_status'] == 'PASS' for r in mine)}/{len(mine)}"
              + ''.join(f"  [{r['dataset'][:22]} {r['condition'][:24]}: {r['strict_status']}]" for r in mine if r['strict_status'] != 'PASS'))
