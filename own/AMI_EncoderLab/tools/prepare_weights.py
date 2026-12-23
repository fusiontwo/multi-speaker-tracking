"""Pinned NVIDIA checkpoints. Download only missing files, verify before use."""

import hashlib
import shutil
import time
from urllib.request import urlopen
from tools.paths import (
    ASR_DIR,
    ASR_ID,
    ASR_REVISION,
    DIARIZATION_DIR,
    MODEL_ID,
    REVISION,
)

DIARIZATION = {
    "config.json": "dd795ec07ffa09acf18d231aa3fa8642aa5c521760953754e02559a7413b6873",
    "processor_config.json": "91726746788a024a2f0f2f699a6c3667f0d74e6a0e9288fc44fe3018e23af68e",
    "model.safetensors": "c074d86335b3b794f8fa5edc25594558f128bdb3914d27806a3a5a2e44963cb6",
}
ASR = {
    "config.json": "dffe850bc79ad2b0f8117804502b24d2c4a445aafbed4c1e40f8d78e0cb44065",
    "generation_config.json": "6ce531b39df8046cc8dbbe29dc64458b72972011d4717e160e6efb2c1af198d1",
    "model.safetensors": "bddd8a7300826efd19cf7e01f1c7db8402bed6786fc4c7739632894f69c71473",
    "processor_config.json": "cf35efc9abdd0963db7e96967f8a91d9c8243803b9f6bbd900aa936ee3ce42f3",
    "tokenizer.json": "60dc0361763fa3cd62df60f34fca3e61134676a939967853931db5f3869b2db2",
    "tokenizer_config.json": "0665bee664daf39a155e5ee013bb1d885c58b4901994abc07b9a6b3904cce132",
}


def verify(path, digest):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(
                f"Checksum mismatch: {path}. Remove this file before retrying."
            )


def fetch(folder, model, revision, files):
    folder.mkdir(exist_ok=True, parents=True)
    for name, digest in files.items():
        target = folder / name
        if target.exists():
            verify(target, digest)
            continue
        print(f"Downloading {model}/{name}", flush=True)
        tmp = target.with_suffix(target.suffix + ".part")
        url = f"https://huggingface.co/{model}/resolve/{revision}/{name}"
        for retry in range(3):
            try:
                with urlopen(url, timeout=180) as src, tmp.open("wb") as out:
                    shutil.copyfileobj(src, out, 1024 * 1024)
                verify(tmp, digest)
                tmp.replace(target)
                break
            except (OSError, ValueError):
                tmp.unlink(missing_ok=True)
                if retry == 2:
                    raise
                time.sleep(2**retry)


def ensure_weights(diarization=True):
    if diarization:
        fetch(DIARIZATION_DIR, MODEL_ID, REVISION, DIARIZATION)
    fetch(ASR_DIR, ASR_ID, ASR_REVISION, ASR)


if __name__ == "__main__":
    ensure_weights()
