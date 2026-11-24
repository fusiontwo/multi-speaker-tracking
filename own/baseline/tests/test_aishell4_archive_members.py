import gzip
import hashlib
import io
import random
import tarfile

import pytest

from scripts.verify_aishell4_archive_members import decode_member


def test_original_flac_header_from_inside_gzip_without_its_prefix():
    rng = random.Random(83)
    pcm = rng.randbytes(1024 * 16)
    layout = (16000 << 44) | (7 << 41) | (15 << 36) | 1024
    info = b"fLaC" + b"\x80\x00\x00\x22" + bytes(10) + layout.to_bytes(8, "big") + hashlib.md5(pcm).digest()
    name = "train_M/wav/example.flac"
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for path, body in [("train_M/prefix", rng.randbytes(800000)), (name, info + rng.randbytes(50000))]:
            member = tarfile.TarInfo(path)
            member.size = len(body)
            tar.addfile(member, io.BytesIO(body))
    window = gzip.compress(buf.getvalue(), mtime=0)[400000:]
    result = decode_member(window, name, 50000 + len(info))
    assert result["flac_streaminfo"] == dict(sample_rate=16000, channels=8, bits_per_sample=16,
                                              samples=1024, pcm_md5=hashlib.md5(pcm).hexdigest())
    with pytest.raises(ValueError, match="Wrong original tar entry"):
        decode_member(window, name, 42)
    with pytest.raises(ValueError, match="No matching tar member"):
        decode_member(window, "train_M/wav/other.flac", 50000 + len(info))


def test_changed_downmix_cannot_match_original_archive_pcm():
    from scripts.acquire_aishell4_individual import OPENSLR
    from scripts.acquire_aishell4_training import SIZES
    from scripts.finalize_aishell4_individual import verify_native

    ids = {f"record_{i}" for i in range(8)}
    info = dict(samples=20, pcm_md5="a"*32, sample_rate=16000, channels=8, bits_per_sample=16)
    headers = {sid: dict(name=f"train_M/wav/{sid}.flac", flac_streaminfo=info) for sid in ids}
    archives = [dict(url=url+"/train_M.tar.gz", archive_bytes=SIZES["train_M"], catalog_sha256="b"*64,
                     recordings=headers) for url in OPENSLR.values()]
    decoded = dict(catalog_sha256="b"*64, recordings={sid: dict(flac_streaminfo=info, original_flac_sha256="c"*64,
                   mono_file_sha256="d"*64, mono_pcm_sha256="e"*64) for sid in ids})
    inputs = {sid: dict(original_sha256="c"*64, mono_sha256="d"*64, mono_int32le_sha256="e"*64, frames=20)
              for sid in ids}
    verify_native(*archives, decoded, inputs, ids)
    inputs["record_3"]["mono_int32le_sha256"] = "f"*64
    with pytest.raises(ValueError, match="record_3"):
        verify_native(*archives, decoded, inputs, ids)
