"""Compare PATSE's TEIDAN selection with the corpus authors' published recording and IPU table."""
import argparse
import json
from pathlib import Path
import re
import subprocess

from bs4 import BeautifulSoup

from common.file_hash import sha256_file


def verify(corpus, patse):
    paper = subprocess.check_output(["pdftotext","-raw",str(patse),"-"],text=True)
    plain = " ".join(paper.split())
    if not all(x in plain for x in ("English subset (Sessions 01–05)", "2.5 hours", "31.98%")):
        raise ValueError("Unverified PATSE language, group range or cohort description")
    html = BeautifulSoup(corpus.read_bytes(),"html.parser")
    table, = [t for t in html.select("table") if "E01_life" in t.get_text()]
    recordings = {}
    for row in table.select("tr"):
        fields = [cell.get_text(" ",strip=True) for cell in row.select("td,th")]
        for i, name in enumerate(fields):
            if not re.fullmatch(r"E\d\d_(life|island|travel)", name):
                continue
            minutes, seconds = map(int,fields[i+1].split(":"))
            units = list(map(int,fields[i+2].split("/")))
            if name in recordings or len(units)!=3:
                raise ValueError("Unrecognized English source table layout")
            recordings[name] = dict(seconds=minutes*60+seconds, ipu_counts_ABC=units)
    original = {f"E{n:02}_{topic}" for n in range(1,12) for topic in ("life","island","travel")}
    if set(recordings)!=original:
        raise ValueError("Incomplete English corpus source table")
    selected={name:r for name,r in recordings.items() if int(name[1:3])<=5}
    return dict(corpus_table_sha256=sha256_file(corpus), patse_publisher_pdf_sha256=sha256_file(patse),
                corpus_url="https://arxiv.org/html/2609.00802v1", patse_url="https://sap.ist.i.kyoto-u.ac.jp/lab/bib/intl/WAN-INTERSP26.pdf",
                english_corpus_recordings=len(recordings), candidate_evaluation_recordings=selected,
                seconds=sum(r["seconds"] for r in selected.values()),
                ipus=sum(sum(r["ipu_counts_ABC"]) for r in selected.values()),
                author_verified_paired_audio_and_reference=False,
                scope="Corpus Table 2 English groups 01–05, three topics per group. Candidate PATSE file IDs inferred from the two publications. Per-IPU words, array waveforms and Table 3 scorer inputs unavailable from this table.")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("corpus","patse","output"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    result=verify(a.corpus,a.patse)
    with a.output.open("x") as stream:
        json.dump(result,stream,indent=2)
        stream.write("\n")
    print(len(result["candidate_evaluation_recordings"]),result["seconds"],result["ipus"])
