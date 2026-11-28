"""Failure type of every non-passing condition (technical audit of 2026-11-28), from evidence/status-levels.csv.

    python3 tools/audit_classification.py

Types: A inference not finished, B official code versus our implementation, C dataset or preprocessing, D inference settings
or runtime environment, E post-processing or scoring, F official data / weights / settings unpublished or not accessible,
G the official implementation itself does not reproduce the paper, H only the second-installation run is missing, I cause
not identified.  `basis` says whether the type is a demonstrated FACT or a HYPOTHESIS with a named deciding test.
Writes evidence/audit-classification-20261128.csv.  Edit RULES when evidence changes; nothing is inferred from scores.
"""
import csv
from collections import Counter
from pathlib import Path

base = Path(__file__).resolve().parents[1]
E = 'evidence/inputs/'
LICENSED = ('F', 'FACT', '', '', 'licensed corpus not available on this machine', 'missing_assets.md')
# (model, dataset prefix, condition substring) -> primary, basis, secondary, secondary basis, statement, evidence
RULES = [
    ('community', 'AliMeeting', '', 'C', 'FACT', '', '',
     "our input is channel index 0; the authors' benchmark posteriors are reproduced only by channel index 1 of the 8-channel file (20/20 meetings)",
     E+'community-benchmark-protocol-first-divergence.json'),
    ('community', 'MSDWild', '', 'I', 'FACT', 'C', 'FACT',
     "the authors' UEM ends at the last reference turn; with it the stored outputs score 23.331 instead of 23.416 (published 22.8); the remaining +0.53 has no identified cause, audio and reference match",
     E+'community-benchmark-protocol-first-divergence.json'),
    ('community', 'AVA-AVD', '', 'C', 'FACT', 'F', 'FACT',
     "our 5-minute excerpts differ from the benchmark audio in 39 of 54 files; the authors' cutting command or audio is unpublished",
     E+'community-benchmark-protocol-first-divergence.json'),
    ('community', 'CALLHOME', '') + LICENSED, ('community', 'DIHARD', '') + LICENSED,
    ('community', 'Ego4D', '') + LICENSED, ('community', 'REPERE', '') + LICENSED,
    ('diarizen', 'AISHELL-4', '2-speaker', 'C', 'FACT', 'F', 'FACT',
     "the README's SoX mono conversion dithers from a clock seed (0/20 files identical between conversions); they give 9.824, 9.984 and 9.939 with -R (published 9.8), one meeting flips 6 to 5 speakers; the authors' mono files are unpublished; batch 4 instead of 32 is untested on meeting-length input",
     E+'audit-official-vs-pipeline-diarizen-arraydps.json'),
    ('diarizen', 'DIHARD', '') + LICENSED,
    ('dicow', 'LibriSpeechMix 2', 'DiariZen', 'H', 'FACT', '', '', 'first installation 3.0885 (published 3.1); second installation running', 'outputs/dicow-lsmix-2-diar-direct-ctc-native/score.json'),
    ('dicow', 'Libri2Mix both', 'oracle', 'A', 'FACT', 'I', 'HYPOTHESIS',
     'run at 672/3000 recordings; partial tcpWER 8.31 (bootstrap 95% 7.64-8.98) against 9.7: decided by the full split', 'outputs/dicow-libri2-both-oracle-ctc-native'),
    ('dicow', '', '', 'A', 'FACT', '', '', 'official decode queued or running; dataset, checkpoint and settings as in the eight passing conditions', E+'dicow-group-size-pilot.json'),
    ('nemotron', 'DIHARD', '') + LICENSED, ('nemotron', 'CALLHOME', '') + LICENSED,
    ('nemotron', 'NOTSOFAR1 MHM', '', 'F', 'FACT', 'D', 'HYPOTHESIS',
     "the headset-mix recipe is unpublished; the card's odd correct-session counts cannot come from one mix used for both device records",
     E+'nemotron-speaker-count-first-divergence.json'),
    ('nemotron', 'AliMeeting Test Near', '30.4', 'F', 'FACT', 'D', 'HYPOTHESIS',
     'the headset-mix definition is unpublished; one session count differs (19/20 against 18/20)', E+'nemotron-speaker-count-first-divergence.json'),
    ('nemotron', 'AMI Test SDM', '1.04', 'D', 'FACT', '', '',
     'release-pinned stacks: cu13 12.815 / 87.5 / 0.125 inside, cu12 (torch 2.11.0+cu129) 12.697, 0.003 outside; the two official stacks differ by 0.118 DER on identical inputs',
     'outputs/nemo-official-cu1[23]-sdm-1.04/score.json'),
    ('nemotron', 'NOTSOFAR1 SC', '1.04', 'A', 'FACT', 'D', 'HYPOTHESIS', 'official-stack run queued; the torch 2.8.0 entry is outside the card', 'tools/night_nemo_official.py'),
    ('nemotron', 'NOTSOFAR1 SC', '0.64', 'A', 'FACT', 'D', 'HYPOTHESIS', 'official-stack run queued; the torch 2.8.0 entry is outside the card', 'tools/night_nemo_official.py'),
    ('nemotron', 'NOTSOFAR1 SC', '0.32', 'A', 'FACT', 'D', 'HYPOTHESIS', 'official-stack run queued; the torch 2.8.0 entry is outside the card', 'tools/night_nemo_official.py'),
    ('nemotron', '', '', 'G', 'FACT', 'D', 'HYPOTHESIS',
     "the release's pinned stack (torch 2.12.0+cu132, Python 3.13), unmodified official script, card arguments, released checkpoint and the verified inputs give values outside the card; the card's evaluation GPU and exact stack are not stated (D: numerics near decision thresholds); pending official-stack runs keep their torch 2.8.0 entry",
     'outputs/nemo-official-cu13-*/score.json'),
    ('lseend', 'AMI dev', 'oracle SAD', 'F', 'FACT', 'C', 'HYPOTHESIS',
     "53,165 errors against 53,163.2 allowed; the authors' 8 kHz files or resampling command are unpublished and the resampler moves the score (16.84 soxr, 16.54 SoX)",
     E+'lseend-oracle-sad-official-scorer.json'),
    ('lseend', 'Sim', '', 'F', 'FACT', '', '', 'Switchboard / SRE sources are licensed and the 500-mixture lists are unpublished', E+'lseend-oracle-sad-official-scorer.json'),
    ('lseend', '', '') + LICENSED,
    ('dixtral', 'NSF-QA', 'summary', 'B', 'FACT', 'F', 'FACT',
     'decoded by our own loop (recipes/dixtral_summary.py) and scored by our own ROUGE-L (tools/dixtral_rouge.py): the release has no Table 4 scorer; 38.28 against 41.4',
     E+'audit-official-vs-pipeline-dixtral.json'),
    ('dixtral', 'NSF-QA', '', 'F', 'FACT', 'A', 'FACT', 'the Gemini judge prompts and scorer of Table 4 are unpublished; the official-batch decode is at 1,092 of 19,512 inputs', E+'audit-official-vs-pipeline-dixtral.json'),
    ('dixtral', 'Mixer 6', '') + LICENSED,
    ('dixtral', 'AMI SDM', '', 'C', 'HYPOTHESIS', 'F', 'FACT',
     "official code and arguments give 19.685 against 19.4; the excess (256 errors) is smaller than one collapsed stream; the first official decode config names ami-sdm_cutset_test_5min, which is unpublished; deciding test: that manifest",
     E+'audit-official-vs-pipeline-dixtral.json'),
    ('dixtral', '', '', 'G', 'HYPOTHESIS', 'F', 'FACT',
     "every generation argument equals the official decode profile and one runaway loop plus 60 collapsed streams give 25.677 against 24.3; the README load path (base model + FDDT preload + reinit) was never run: deciding test in progress; the unmerged checkpoint is unpublished",
     E+'audit-official-vs-pipeline-dixtral.json'),
    ('moss', 'Podcast', '', 'G', 'FACT', 'F', 'FACT',
     'released weights emit EOS near 16.4k generated tokens in 19/25 recordings with 46k tokens of budget left; maintainers confirm the defect upstream (issues 26, 57)',
     E+'moss-first-divergence-20261128.json'),
    ('moss', 'Movies', '', 'F', 'FACT', 'D', 'FACT',
     "the release has no Table 2 scoring command, budget or reference revision; our run used 5,120 new tokens where the README default is 2,048 (CER 8.17 against 6.52-6.56 from the same decode cut at 2,048; published 6.36/12.76); one clip carries 33% of the errors",
     E+'audit-official-vs-pipeline-moss.json'),
    ('moss', '', '', 'A', 'FACT', 'F', 'FACT', '18/20 recordings decoded per installation; the paper states no split, channel or prompt for AliMeeting and no scorer', E+'moss-first-divergence-20261128.json'),
    ('spatex', '', 'fixed-array training', 'F', 'FACT', '', '', 'the fixed-array checkpoint 97.pt is not released', E+'spatex-phasecoder-official-assets-20261128.json'),
    ('spatex', '', '9–10', 'F', 'FACT', '', '', 'the 9-10 microphone sets and their builder are not released', E+'spatex-phasecoder-official-assets-20261128.json'),
    ('spatex', '', '', 'F', 'FACT', 'C', 'FACT',
     "the authors scored saved WAVs that are not released; the registered scores are on scenes of the published builder (microphone count equal in 73/500); with seed 42+idx the official evaluator gives 12.906 and 14.231 against 12.90 and 14.23, but 0/500 per-scene values are equal, so identity is not shown",
     E+'audit-official-vs-pipeline-spatex-phasecoder.json'),
    ('phasecoder', '', '1.5M', 'F', 'FACT', '', '', 'only the 6M checkpoint is released', E+'spatex-phasecoder-official-assets-20261128.json'),
    ('phasecoder', '', '', 'F', 'FACT', 'E', 'HYPOTHESIS',
     'recording lists, speech detector and averaging are defined by no paper version or release, so decoding, frame selection and scoring are ours; the scored runs use the release model code (bit-identical on 8 recordings), the official loader fails with current jax/flax/orbax',
     E+'audit-official-vs-pipeline-spatex-phasecoder.json'),
    ('arraydps', 'SMS-WSJ', '', 'F', 'FACT', 'A', 'FACT', 'needs licensed WSJ0 (LDC93S6B)', 'evidence/ARRAYDPS.md'),
    ('arraydps', '', '', 'A', 'FACT', 'B', 'FACT',
     'full-split sampling needs about 1,167 GPU-hours per installation (221 of 120,000 trials done); the benchmark sampler is the arraydps-equations tree (guidance rewritten to the paper appendix), not the released code, which stops at import; stopped as lowest priority',
     E+'audit-official-vs-pipeline-diarizen-arraydps.json'),
]
rows = []
with (base/'evidence/status-levels.csv').open() as stream:
    for r in csv.DictReader(stream):
        if r['strict_status'] == 'PASS':
            continue
        for model, dataset, condition, *rule in RULES:
            if r['model'] == model and r['dataset'].startswith(dataset) and condition in r['condition']:
                break
        else:
            raise SystemExit(f'no rule for {r}')
        rows.append(dict(condition_id=r['condition_id'], model=r['model'], dataset=r['dataset'], condition=r['condition'],
                         status=r['strict_status'], primary=rule[0], primary_basis=rule[1], secondary=rule[2],
                         secondary_basis=rule[3], statement=rule[4], evidence=rule[5]))
target = base/'evidence/audit-classification-20261128.csv'
with target.open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(len(rows), 'non-passing conditions')
print('primary', dict(sorted(Counter(r['primary'] for r in rows).items())))
print('primary by basis', dict(sorted(Counter(r['primary']+':'+r['primary_basis'] for r in rows).items())))
for model in dict.fromkeys(r['model'] for r in rows):
    print(f'{model:11s}', dict(sorted(Counter(r['primary'] for r in rows if r['model'] == model).items())))
