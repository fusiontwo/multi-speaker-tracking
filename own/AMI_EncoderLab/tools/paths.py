"""실행 위치가 달라져도 프로젝트 내부의 파일을 같은 곳에서 읽는다."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SAMPLE_DIR = DATA_DIR / "sample"
SPATIAL_WEIGHTS = ROOT / "models" / "spatial" / "weights.npz"
DIARIZATION_DIR = ROOT / "models" / "diarization"

MODEL_ID = "nvidia/Nemotron-3-Diarization"
REVISION = "52a432672732425e4c19765b9fec9b5810e6f4ba"
ASR_DIR = ROOT / "models" / "asr"
ASR_ID = "nvidia/nemotron-speech-streaming-en-0.6b"
ASR_REVISION = "ebe59e5a817142986528bbbee5dba8db7b38ed50"
