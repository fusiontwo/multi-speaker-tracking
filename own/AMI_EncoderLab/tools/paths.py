"""실행 위치가 달라져도 프로젝트 내부의 파일을 같은 곳에서 읽는다."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SAMPLE_DIR = DATA_DIR / "sample"
SPATIAL_WEIGHTS = ROOT / "models" / "spatial" / "weights.npz"
CONTEXT_WEIGHTS = ROOT / "models" / "context" / "weights.safetensors"
DIARIZATION_DIR = ROOT / "models" / "diarization"

MODEL_ID = "nvidia/Nemotron-3-Diarization"
REVISION = "52a432672732425e4c19765b9fec9b5810e6f4ba"
