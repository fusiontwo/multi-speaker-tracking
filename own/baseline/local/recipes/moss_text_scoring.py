"""Apply the three published Appendix A.2 substitutions before the released corpus reducer."""
import re
from benchmarks.metrics.transcribe_diarize_metrics import DiarizationRow, compute_diarization_metrics


def appendix_text(text):
    for pattern in (r'\s*\(.*?\)', r'<.*?>', r'\[(?!S\d+\]).*?\]'):
        text=re.sub(pattern,'',text)
    return text


def normalized_release_score(rows):
    cleaned=[DiarizationRow(row.sample_id,row.audio_path,appendix_text(row.reference_text),appendix_text(row.prediction_text))
             for row in rows]
    metrics=compute_diarization_metrics(cleaned).metrics_percent
    return {k:metrics[k] for k in ('cer_no_spk','cp_cer','delta_cer','cer_no_spk_cp_valid',
                                    'cer_valid_samples','cp_cer_valid_samples','count')}
