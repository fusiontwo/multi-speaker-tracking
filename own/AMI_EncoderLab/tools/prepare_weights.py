"""python -m tools.prepare_weights · 화자 활동 모델 가중치 다운로드와 무결성 확인."""

import hashlib
import shutil
import urllib.request

from tools.paths import DIARIZATION_DIR, MODEL_ID, REVISION


def download():
    dest = DIARIZATION_DIR
    endpoint = f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}"
    expected = {
        "config.json": "dd795ec07ffa09acf18d231aa3fa8642aa5c521760953754e02559a7413b6873",
        "processor_config.json": "91726746788a024a2f0f2f699a6c3667f0d74e6a0e9288fc44fe3018e23af68e",
        "model.safetensors": "c074d86335b3b794f8fa5edc25594558f128bdb3914d27806a3a5a2e44963cb6",
    }
    dest.mkdir(exist_ok=True, parents=True)
    for name, sha in expected.items():
        target = dest / name
        tmp = dest / (name + ".part")
        print(name, flush=True)
        if not target.exists():
            with (
                urllib.request.urlopen(f"{endpoint}/{name}", timeout=180) as src,
                tmp.open("wb") as f,
            ):
                shutil.copyfileobj(src, f)
        fpath = target if target.exists() else tmp
        with fpath.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError(f"파일 확인 실패 {fpath}")
        if fpath == tmp:
            tmp.rename(target)


if __name__ == "__main__":
    download()
