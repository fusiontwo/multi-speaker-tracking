"""실행 위치가 달라져도 프로젝트 내부의 파일을 같은 곳에서 읽는다."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

SPATIAL_WEIGHTS = ROOT / "models" / "spatial" / "weights.npz"
DIARIZATION_DIR = ROOT / "models" / "diarization"

MODEL_ID = "nvidia/Nemotron-3-Diarization"
REVISION = "52a432672732425e4c19765b9fec9b5810e6f4ba"
ASR_DIR = ROOT / "models" / "asr"
ASR_ID = "nvidia/nemotron-speech-streaming-en-0.6b"
ASR_REVISION = "ebe59e5a817142986528bbbee5dba8db7b38ed50"


# If unzipped beside the earlier project, reuse verified weights in place.
# Fetch into this project when a complete existing checkpoint is unavailable.
def _reuse(local):
    if local.exists():
        return local

    required = ["model.safetensors", "config.json", "processor_config.json"]
    if local.name == "asr":
        required += [
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
        ]
    for project in ("Array8_EncoderLab", "ICSI_EncoderLab", "AMI_EncoderLab"):
        other = ROOT.parent / project / "models" / local.name
        if all((other / n).is_file() for n in required):
            return other
    return local


DIARIZATION_DIR, ASR_DIR = _reuse(DIARIZATION_DIR), _reuse(ASR_DIR)
