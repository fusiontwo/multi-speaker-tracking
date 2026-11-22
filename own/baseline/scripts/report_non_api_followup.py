"""User-deferred API scope and actually executed non-API evidence."""
import json
from pathlib import Path


def non_api_followup(r):
    proof=json.loads(Path('results/logs/non_api_followup_validation.json').read_text())
    clock=json.loads(Path('results/metrics/libricss_reference_clock_v2/figure_summary.json').read_text())
    r.h('Non-API implementation and reference-alignment follow-up')
    r.p('The user has deferred paid GPT-4o-mini routing and the dependent full RAISE benchmark. '
        'No OpenAI API request was made in this follow-up. Original seven-paper reproduction and full A-E '
        'remain incomplete; the following are verified additions, not replacements for missing training.')
    r.table(['Verified addition','Actual result','Limit'],[
        ['Derived-cache archival',f"120 files; {proof['recovered_bytes']/1e9:.3f} GB recovered",'Exact decompressed SHA256; raw data unchanged'],
        ['Reference timing audit','1,103 dev windows; 5 fitted recordings','0L calibration insufficient; no Test fitting'],
        ['Independent reference check','0 / 6 complete alignments accepted','No SI-SDR/SDR or invented source images'],
        ['Full MC / cited MVDR','61,086,340 parameters; 3 actual mask-loss updates','Oracle activity; software fixture, no joint NSD training'],
        ['Unit tests at this stage',f"{proof['unit_tests']} passed",'Software correctness, not benchmark fidelity']], [128,182,183])
    r.p('The timing model uses one common affine rate per recording and separate speaker delays. '
        'Calibration and validation windows alternate chronologically within each speaker and do not overlap. '
        'Five fitted recording rates span 14.13-16.16 ppm. On 464 matched validation windows, fixed-delay versus '
        f"affine median absolute residuals are {clock['residuals']['fixed_residual_samples']['median_samples']:.3f} and "
        f"{clock['residuals']['affine_residual_samples']['median_samples']:.3f} samples; their 95th percentiles are "
        f"{clock['residuals']['fixed_residual_samples']['p95_samples']:.3f} and "
        f"{clock['residuals']['affine_residual_samples']['p95_samples']:.3f} samples. "
        'The central error improves while the tail does not. Only 4 of 40 fitted speaker-recording pairs pass the '
        'frozen half-sample median/two-sample 95th-percentile limits; no recording passes completely. The 77 validation '
        'windows in the unfitted 0L recording enter neither comparison. This is one parent session and no population '
        'confidence interval is inferred. Apparent timing drift does not establish hardware-clock causation.')
    r.fig('libricss_reference_clock')
    r.p('The new MCA objective explicitly follows the printed mask-domain MAE in DCF-DS Eqs. 21-24 and MCA Eq. 5. '
        'Source/mixture ratios above one are retained; undefined zero denominators are rejected without an invented '
        'epsilon. On two 3-second intervals of the original NOTSOFAR sample, the complete 3-slot MC network takes '
        'three Adam updates with losses 0.487545, 0.464582, 0.450799. The activity input is oracle. Borderline activity '
        'frames are excluded from supervised losses. This is not joint NSD/MC training or an accuracy result. '
        'The noise-head gradient stays exactly zero under the printed speaker-mask objective; its unpublished '
        'supervision remains unresolved rather than silently adding a new loss.')
    r.p('Both real-input mask outputs pass through the unchanged numerical functions of the cited NOTSOFAR '
        'seven-channel MVDR. Exact frame alignment is checked before calling the original code. Original WTA, '
        'unnormalized SCM, reference channel 0 and numerical floors are retained. This implementation choice is auditable '
        'but does not establish the unreleased MCA configuration. The failed score-encoding and CUDA-determinism '
        'attempts, corrected run, full fixture checkpoint, raw spectra and hash evidence are retained. '
        'Commands, equation mappings and remaining requirements: docs/non_api_followup.md. '
        'Verification: results/logs/non_api_followup_validation.json.')
