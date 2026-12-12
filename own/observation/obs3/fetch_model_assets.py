"""Restore the additional public model assets used by this workspace."""

import hashlib
import os
import shutil
import subprocess

from manifest import HERE

ASSETS = HERE / "assets"
HUB = "https://huggingface.co"
GITHUB = "https://github.com"
RAW = "https://raw.githubusercontent.com"


def download(name, url, sha):
    path = ASSETS / name
    path.parent.mkdir(parents=True, exist_ok=True)

    def digest(p):
        with p.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    if path.is_file() and digest(path) == sha:
        return path
    partial = path.with_name(path.name + ".download")
    interface = os.environ.get("MODEL_DOWNLOAD_INTERFACE")
    network = ["--interface", interface] if interface else []
    subprocess.run(
        ["curl", *network, "-fL", "--retry", "3", "-C", "-", "-o", str(partial), url], check=True
    )
    if digest(partial) != sha:
        raise ValueError(f"Unexpected digest for {partial}")
    partial.replace(path)
    return path


def checkout(name, repository, revision):
    path = ASSETS / name
    if not path.exists():
        subprocess.run(
            ["git", "clone", "--no-checkout", f"{GITHUB}/{repository}.git", str(path)], check=True
        )
        subprocess.run(["git", "-C", str(path), "checkout", "--detach", revision], check=True)
    head = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if head != revision:
        raise ValueError(f"{path} is at {head}, expected {revision}")


def figure_bold_font():
    font = ASSETS / "corefonts/Timesbd.TTF"
    expected = "4357b63cef20c01661a53c5dae70ffd20cb4765503aaed6d38b17a57c5a90bff"
    if font.exists() and hashlib.sha256(font.read_bytes()).hexdigest() == expected:
        return font
    archive = download(
        "corefonts/times32.exe", "https://downloads.sourceforge.net/corefonts/times32.exe",
        "db56595ec6ef5d3de5c24994f001f03b2a13e37cee27bc25c58f6f43e8f807ab",
    )
    contents = subprocess.check_output(["bsdtar", "-xOf", str(archive), "Timesbd.TTF"])
    if hashlib.sha256(contents).hexdigest() != expected:
        raise ValueError("Unexpected Times New Roman Bold font in the archive")
    font.write_bytes(contents)
    return font


def main():
    ASSETS.mkdir(exist_ok=True)
    checkout("neural_srp", "egrinstein/neural_srp", "0ec639f028987ca3d9d3764331f6d65ff455f9a8")
    checkout("wespeaker", "wenet-e2e/wespeaker", "9fecd6cb4f47475d01761d87c826298dff4ef18c")
    checkout("3D-Speaker", "modelscope/3D-Speaker", "065629c313eaf1a01c65c640c46d77e61e9607b4")
    wespeaker = (
        f"{HUB}/Wespeaker/wespeaker-voxceleb-resnet293-LM/resolve/6e6bffe5bf3d772a1f143dc6dbfea58a0799ea83"
    )
    download(
        "resnet293.pt",
        wespeaker + "/avg_model.pt",
        "e7b8447ea84345e26432461b4dda224d1af34a3985a438268e0dfbbde059b1ce",
    )
    download(
        "eres2netv2.ckpt",
        "https://modelscope.cn/models/iic/speech_eres2netv2_sv_zh-cn_16k-common/resolve/v1.0.1/pretrained_eres2netv2.ckpt",
        "0eb4057106b2573dd7b132cf0c36273ab29afd192c1610f80baa9c556dbb963c",
    )
    wavlm = (
        f"{HUB}/bezzam/wavlm_large_finetune_seed_tts_eval/resolve/f127f699a44abb1c6e05f03522bd1b8c48be3184"
    )
    download(
        "wavlm_large_finetune.pth",
        wavlm + "/wavlm_large_finetune.pth",
        "51f07e3b94d9e0262a6a675ef5a087be3dd09e8c62e9d886827f44f82fe7f94b",
    )
    adapter = "unispeech_speaker/"
    unispeech = f"{RAW}/microsoft/UniSpeech/6112826ac13a4327f4c9a7afa2a505e35b763514/downstreams/speaker_verification/models"
    download(
        adapter + "ecapa_tdnn.py",
        unispeech + "/ecapa_tdnn.py",
        "9571bb524980c1447d64c4fadaa31a4772d0ca1e9864d523c091ed600ff134e6",
    )
    s3prl = f"{RAW}/s3prl/s3prl/7ab62aaf2606d83da6c71ee74e7d16e0979edbc3/s3prl/upstream/wavlm/"
    for name, sha in [
        ("WavLM.py", "de2b981038102edafd88f0aa80bf1d9d0ecab8a8da83aff60f3139a58512dcf2"),
        ("modules.py", "7a06a14a7dc95c5f65cd6b09ed126013821512489dcfec2e58bd8b544ce46656"),
    ]:
        download(adapter + name, s3prl + name, sha)
    shutil.copyfile(HERE / "wavlm_upstream.py", ASSETS / adapter / "utils.py")
    name = "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"
    quant = f"{HUB}/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/a483e9e6cbd595906af30beda3187c2663a1118c/"
    download(name, quant + name, "ac0e2c1189e055faa36eff361580e79c5bd6f8e76bffb4ce547f167d53e31a61")
    release = (
        f"{GITHUB}/ggml-org/llama.cpp/releases/download/b12939/llama-b12939-bin-ubuntu-cuda-12.8-x64.tar.gz"
    )
    archive = download(
        "llama-cuda.tar.gz", release, "7daafb3c353abf1405e33dbe4ab47a6d076bbea456ebfebece91d7b11c9e5a7e"
    )
    if not (ASSETS / "llama-b12939/llama-server").is_file():
        subprocess.run(["tar", "-xf", str(archive), "-C", str(ASSETS)], check=True)


if __name__ == "__main__":
    main()
