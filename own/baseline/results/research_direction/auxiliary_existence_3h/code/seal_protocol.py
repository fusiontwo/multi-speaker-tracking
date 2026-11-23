"""Record the four policies, fixed inference features, label rules and estimands before looking at test ROC outcomes."""

from pathlib import Path
from auxlib import OUT, digest, save
from blind_features import A, S

code = Path(__file__).parent
if __name__ == "__main__":
    spec = dict(
        files={
            f: digest(code / f)
            for f in [
                "auxlib.py",
                "cohort_aux.py",
                "stream_io.py",
                "extract_aux.py",
                "model_pairs.py",
                "blind_features.py",
                "witness.py",
                "certify.py",
                "image_witness.py",
                "fit_aux.py",
                "verify_aux.py",
                "metrics_aux.py",
            ]
        },
        original_freeze=dict(
            commit="d342fdda05a464141badc65463a9be3e809b6b01",
            protocol_sha256="b28663186cc645f3e20cb5a60e0c5b9d51c56774050d6e9e3b09b6b30165b390",
            amendment="Formatted new sprint code and bounded diagnostic source-share at zero when all held-out unique powers are negative. A positive minimum unique-power gate already excludes such rows. A single-class resampling guard covers all-negative labels. Feature definitions, operating thresholds and research estimands were retained.",
        ),
        primary="source-purged original directional proposals on research test parents 6-9. Trained on parents 0-3. Threshold frozen on 4-5 at <=10% empirical FAR.",
        criteria="CONDITIONAL GO for signal availability with limited coverage. Additional spatial contribution supported only by positive held-out delta at matched 10% FAR with paired uncertainty excluding zero; four test parents limit generalization. NOTSOFAR requires separate ownership evidence.",
        sources="Primary source-matched observers test unique cross-validated explained energy, current waveform attribution and band-envelope agreement. Unknown and mixed outputs are excluded from binary label metrics.",
        additional_witness="A cross-fitted room impulse response trained on independent solo blocks can quarantine contradicted labels. It cannot promote an unknown. Same-source calls require auxiliary source share >=.85 and runner unique power <=.08 when multiple references are plausible.",
        acoustic=A,
        spatial=S,
        negative="LEAKAGE or ARTIFACT only",
        no_verification="accept all. Ties yield AUROC .5 and AP prevalence; no deployable matched-FAR operating point.",
        prohibitions="No model update, cross-set speaker ID, test threshold selection, ground-truth signal as a verifier feature, or new registration state.",
    )
    save(OUT / "protocol.json", spec)
