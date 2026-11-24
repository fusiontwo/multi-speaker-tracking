"""Read publisher artifacts and check local Git trees against the published pins."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit
import subprocess

import requests

from common.file_hash import sha256_file


def inspect_url(url):
    try:
        with requests.get(url, timeout=(10, 35), headers={"User-Agent": "reproduction-audit"}, stream=True) as response:
            h = hashlib.sha256()
            size = 0
            body = bytearray()
            for chunk in response.iter_content(1 << 17):
                h.update(chunk)
                size += len(chunk)
                if "json" in response.headers.get("Content-Type", "") and size <= 4 << 20:
                    body.extend(chunk)
            summary = {}
            if body and len(body) == size and response.ok:
                data = json.loads(body)
                if isinstance(data, list):
                    summary["returned_items"] = len(data)
                    summary["ids_or_names"] = [item.get("id", item.get("name")) for item in data if isinstance(item, dict)][:100]
                elif "total_count" in data:
                    summary["total_count"] = data["total_count"]
            return dict(**summary, url=url, resolved=response.url, status=response.status_code, bytes=size,
                        sha256=h.hexdigest(), content_type=response.headers.get("Content-Type"))
    except requests.RequestException as exc:
        return dict(url=url, error=str(exc))


def source(item):
    name, spec = item
    locations = {"DiariZen": "../../motivation_exp/runs/20261105_adversarial/third_party/DiariZen",
                 "sms_wsj": ".runtime/repro16_sources/sms_wsj", "dover_lap_2020": ".runtime/repro16_sources/dover_paper",
                 "dover_kaldi_overlap": ".runtime/repro16_sources/kaldi_overlap", "dover_rpnsd": ".runtime/repro16_sources/rpnsd",
                 "dover_sc_overlap": ".runtime/audit16-sklearn"}
    path = Path(locations.get(name, f"vendor/{name}"))
    def git(*args):
        return subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True)
    repo = spec["url"].removesuffix(".git").split("github.com/")[-1]
    result = dict(path=str(path), expected_commit=spec["commit"], url=spec["url"])
    if path.exists() and git("rev-parse", "--show-toplevel").stdout.strip() == str(path.resolve()):
        result.update(head=git("rev-parse", "HEAD").stdout.strip(), tracked_changes=git("diff", "--name-status", "HEAD").stdout.splitlines(),
                      origin=git("remote", "get-url", "origin").stdout.strip())
    if name == "sglang_omni_metrics":
        files = {}
        for file in sorted(path.rglob("*.py")):
            relative = file.relative_to(path).as_posix()
            remote = inspect_url(f"https://raw.githubusercontent.com/{repo}/{spec['commit']}/{relative}")
            files[relative] = dict(local_sha256=sha256_file(file), publisher=remote,
                                   matches=remote.get("sha256") == sha256_file(file))
        result["files"] = files
    result["publisher_commit"] = inspect_url(f"https://github.com/{repo}/commit/{spec['commit']}.patch")
    return name, result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    directory = Path("docs/reproduction")
    papers = json.loads((directory/"papers.json").read_text())
    pins = json.loads((directory/"source_pins.json").read_text())
    urls = {}
    for name, entry in papers.items():
        url = entry["url"]
        if "arxiv.org/abs/" in url:
            url = url.replace("/abs/", "/pdf/") + "v" + entry["versions"][-1]
        elif "/proceedings.mlr.press/" in url:
            stem = url.rsplit("/", 1)[-1].removesuffix(".html")
            volume = urlsplit(url).path.strip("/").split("/")[0]
            url = f"https://raw.githubusercontent.com/mlresearch/{volume}/main/assets/{stem}/{stem}.pdf"
        elif "isca-archive.org" in url:
            url = url.removesuffix(".html") + ".pdf"
        elif "huggingface.co" in url:
            url = url.replace("/tree/", "/blob/") + "/README.md"
        urls[name] = url
    urls["spatiospectral_table_1_v1"] = "https://arxiv.org/pdf/2506.16228v1"
    for key, entry in papers["diarizen"].get("subtargets", {}).items():
        if isinstance(entry, str):
            urls["diarizen_" + key] = entry
    urls["gss_precursor"] = "https://ris.uni-paderborn.de/download/49109/49110/asilomar.pdf"
    urls.update({f"availability_{name}": x["url"] for name, x in json.loads((directory/"public_access.json").read_text()).items()})
    with ThreadPoolExecutor(6) as pool:
        responses = dict(zip(urls, pool.map(inspect_url, urls.values()), strict=True))
        sources = dict(pool.map(source, pins.items()))
    for name, response in responses.items():
        local = Path("docs/papers") / (name + ".pdf")
        if local.exists():
            response["local_pdf_sha256"] = sha256_file(local)
    with args.output.open("x") as f:
        json.dump(dict(publications_and_access=responses, git=sources), f, indent=2)


if __name__ == "__main__":
    main()
