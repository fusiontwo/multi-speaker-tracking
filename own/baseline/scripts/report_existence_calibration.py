"""Report actual development-only fitting and unchanged held-out predictions."""
import json
from pathlib import Path


def existence_calibration_followup(r):
    s=json.loads(Path('results/metrics/beyond_der_temperature/evaluation/summary.json').read_text())
    r.h('Development-fitted count confidence: transfer and limits')
    r.p('The unchanged locally trained EEND-TA models were executed on all 61 development recordings, '
        'yielding 183 new model-recording predictions. One positive temperature per model minimizes '
        'development binary NLL over the nine ordered existence ranks. No Test predictions or labels enter fitting. '
        'The fitted temperatures are applied to previously saved predictions from 129 NOTSOFAR and 54 LibriCSS '
        'recordings. This is an exploratory follow-up after earlier uncalibrated Test analyses, not a pristine holdout '
        'or the missing original pretraining. Paid RAISE API execution remains user-deferred.')
    rows=[]
    for x in s['summary']:
        label={'baseline':'Decoupled','hybrid_alpha1':'Hybrid alpha=1','hybrid_alpha2':'Hybrid alpha=2'}[x['profile']]
        rows.append([x['dataset'],label,f"{x['temperature']:.4f}",
            f"{x['before']['Brier']:.4f} to {x['after']['Brier']:.4f}",
            f"{x['before']['ECE_equal_width_10_bins']:.4f} to {x['after']['ECE_equal_width_10_bins']:.4f}"])
    r.table(['Dataset','Local objective','Temperature','Brier before / after','ECE before / after'],rows,[65,100,65,132,131])
    r.fig('beyond_der_development_calibration_transfer')
    r.p('The decoupled model improves development NLL but worsens Test Brier on both datasets. Its paired '
        '95% whole-parent intervals for Brier change are [+0.007527,+0.010451] on NOTSOFAR and '
        '[+0.024720,+0.026875] on LibriCSS. Both hybrid models improve LibriCSS Brier while worsening '
        'ten-bin ECE. Confidence gains therefore depend on the metric and transfer condition in this local study. '
        'Positive temperatures preserve all 0.5 decisions: no first-stop count or activity output changes. '
        'These rank-event probabilities do not validate recovered words, source identity or false acoustic output.')
    r.p('Limitations: one training seed, missing original pretraining, model selection and calibration share Dev, '
        'previous Test analyses, and distribution/binning dependence. This suggests independently testing a future '
        'verifier against actual recovery correctness; it does not establish a new method or complete Experiment E. '
        'All 4,941 Test query events, paired parent-bootstrap intervals, exact inputs and successful execution '
        'receipts are retained. Commands and qualifications: docs/existence_calibration_followup.md. '
        'Verification: results/logs/existence_calibration_validation.json.')
