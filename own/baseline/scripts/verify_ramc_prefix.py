"""Check whole original test WAV members completed in a contiguous, hash-verified OpenSLR transfer prefix."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile

from scripts.acquire_magicdata_ramc import BLOCK


class VerifiedRanges:
    def __init__(self, source, expected):
        self.source, self.expected = source, expected
        self.index, self.remaining = 0, memoryview(b"")

    def read(self, size):
        if not self.remaining and self.index < len(self.expected):
            data = self.source.read(BLOCK)
            if hashlib.sha256(data).hexdigest()!=self.expected[self.index]:
                raise ValueError(f"Changed OpenSLR range {self.index}")
            self.index += 1
            self.remaining = memoryview(data)
        if size<0:
            raise ValueError("Streaming verifier needs bounded reads")
        chunk=self.remaining[:size]
        self.remaining=self.remaining[len(chunk):]
        return bytes(chunk)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("directory","original_member_identity","output"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    known=dict(json.loads(l) for l in (a.directory/"ranges.jsonl").read_text().splitlines())
    hashes=[]
    while len(hashes) in known:
        hashes.append(known[len(hashes)])
    expected=json.loads(a.original_member_identity.read_text())["original_audio_sha256"]
    actual={}
    with (a.directory/"MagicData-RAMC.tar.partial").open("rb") as stream:
        reader=VerifiedRanges(stream,hashes)
        try:
            with gzip.GzipFile(fileobj=reader) as gz, tarfile.open(fileobj=gz,mode="r|") as tar:
                for member in tar:
                    name=PurePosixPath(member.name)
                    if str(name.parent)!="MDT2021S003/WAV" or name.stem not in expected:
                        continue
                    if not member.isfile() or name.stem in actual:
                        raise ValueError(f"Unexpected test member {name}")
                    with tar.extractfile(member) as src:
                        digest=hashlib.file_digest(src,"sha256").hexdigest()
                    if digest!=expected[name.stem]:
                        raise ValueError(f"Changed publisher waveform {name}")
                    actual[name.stem]=digest
        except EOFError:
            if reader.index!=len(hashes) or reader.remaining:
                raise
    a.output.write_text(json.dumps(dict(contiguous_ranges=len(hashes), verified_prefix_bytes=len(hashes)*BLOCK,
        expected_test_waveforms=len(expected), complete_original_test_waveforms=actual,
        full_archive_verified=False, source="Direct OpenSLR compressed bytes through the final completed range"),indent=2)+"\n")


if __name__=="__main__":
    main()
