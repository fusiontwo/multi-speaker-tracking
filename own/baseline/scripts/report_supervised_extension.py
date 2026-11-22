"""Separate executed software checks from scientific baseline evidence."""
import json
from pathlib import Path
from reportlab.platypus import PageBreak


def supervised_extension(r):
    evidence = json.loads(Path('results/logs/supervised_extension_validation.json').read_text())
    r.flow.append(PageBreak())
    r.h('Supervised implementation follow-up on the single RTX 5080')
    r.p('These additional checks close training-code gaps. They do not add held-out results, establish original-paper reproduction, or support new research observations. Full architectures are retained. GPU allocation includes software-verification overhead and is not a controlled model-efficiency comparison.')
    rows = []
    for label, entry in zip(['SpatialNet Small', 'SpatialNet Large', 'PATSE reconstruction'], evidence['entries']):
        rows.append([label, f"{entry['parameters']:,}", f"{entry['peak_gpu_allocated_bytes']/2**30:.3f} GiB",
            'Real aligned sample' if label.startswith('SpatialNet') else 'Analytic non-speech fixture'])
    r.table(['Complete architecture', 'Parameters', 'Peak allocation', 'Software-test input'], rows, [130,90,95,178])
    r.h('SpatialNet: original supervised loss, resume and full input coverage', 2)
    r.p('The complete 16 kHz, seven-channel Small and Large models execute original PIT source-aggregated SDR, batch2 of four-second inputs, Adam0.001 and norm5 clipping. The released NOTSOFAR sample supplies aligned direct-plus-early targets, including one truly empty output stream. Three supervised updates, original-versus-recomputed gradient parity, bitwise next-update optimizer/RNG resumption and strict checkpoint reload passed. All160,000 input samples survive four-window continuous inference. The sample is not the paper direct-path LibriCSS corpus; no separation quality is scored.')
    r.p('The driver retains the original LibriCSS simulator/sampler, per-epoch LR decay0.99, and ten consecutive checkpoints ending at the best validation epoch. The original session0 ASR worker was missing at this historical contract-check stage; its subsequently completed integration is documented in the following section. Clean train100/360 speech, REVERB noise and the gpuRIR corpus remain unavailable locally. Kernel order follows the paper while normalization follows released defaults, with that uncertainty explicit. Evidence: spatialnet_supervised_contract_small_v3 and spatialnet_supervised_contract_large.')
    r.h('PATSE: connected Eq12-14 optimization and strict supervision', 2)
    r.p('A supervised PT+FT driver now consumes hash-pinned aligned four-channel audio, target, activity and verified geometry, with disjoint Train/Dev identities. Missing labels are rejected. Full-network Eq12-14 differentiation, Adam5e-4, checkpoint and next-update restoration ran on analytic plane waves with known geometry; this is explicitly not speech or room-simulation training. The observed parameter comparison was bitwise equal. Original CUDA adaptive-pooling/attention backward can be nondeterministic, so warnings and FP32 tolerances are retained instead of asserting a universal guarantee.')
    r.p('Unchanged TIGER computes but never consumes its last local/global fusion output: exactly18 parameter tensors have no gradient. A separate upstream test confirms this set; all weights remain and all connected gradients are checked. Optimizer, batch/epsilon/clipping, dev selection and unpublished architecture choices are disclosed reconstruction decisions. The original50h/6h corpus, complete speech training and VAD/ASR evaluation remain missing. Evidence: patse_supervised_contract_v3; failed earlier runs are retained.')
    r.p(f"Historical verification: {evidence['unit_tests']} unit tests passed, with source/audio/checkpoint hashes retained at the recorded source snapshot. Subsequent changes and current tests are audited separately below. No performance figure or Observation is generated from these software fixtures. The seven-baseline original-reproduction status remains incomplete.")
