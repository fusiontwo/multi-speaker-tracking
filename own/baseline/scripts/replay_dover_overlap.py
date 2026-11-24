"""Run the released Kaldi overlap-constrained spectral clustering on the AMI paper test inputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
import re
from pathlib import Path
import subprocess
import sys

import numpy as np

from common.file_hash import sha256_file


def masks(args):
    import h5py
    evidence = json.loads(args.ls_receipt.read_text())
    if evidence["split"] != "test" or len(evidence["recordings"]) != 16:
        raise ValueError("Complete IHM posterior evidence required")
    rows = []
    for sid, row in sorted(evidence["recordings"].items()):
        h5 = args.posterior / (sid + ".h5")
        if sha256_file(h5) != row["paper_posterior_sha256"]:
            raise ValueError(f"Changed posterior for {sid}")
        with h5py.File(h5) as stream:
            p = stream["T_hat"][:]
        if p.shape != (row["paper_frames"],4):
            raise ValueError("Unexpected number of speaker frames")
        active = (p > 0.5).sum(axis=1) > 1
        edges = np.diff(np.r_[False,active,False].astype(int))
        for start, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            # Released AMI config has hop 80 / 8000 Hz and subsampling factor 10.
            rows.append(f"SPEAKER {sid}.Mix-Headset 1 {start/10:.3f} {(stop-start)/10:.3f} <NA> <NA> overlap <NA> <NA>\n")
    with args.output.open("x") as stream:
        stream.writelines(rows)


def cluster(job):
    import kaldiio
    sid, index, ids, front, folder, overlap = job
    src = front/"diarization/spec_clust_overlap.py"
    spec = importlib.util.spec_from_file_location("kaldi_overlap_spectral",str(src))
    author = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(author)
    matrix = kaldiio.load_mat(index)
    if matrix.shape != (len(ids),len(ids)) or not np.isfinite(matrix).all():
        raise ValueError(f"Invalid ordered affinity matrix for {sid}")
    clock = {}
    for entry in (front/"xvectors/segments").read_text().splitlines():
        utt, recording, start, stop = entry.split()
        if recording == sid:
            clock[utt] = (float(start),float(stop))
    if set(clock) != set(ids) or len(ids) != len(clock):
        raise ValueError("Invalid original x-vector time index")
    spans = []
    for line in overlap.read_text().splitlines():
        row = line.split()
        if row[1] == sid:
            spans.append((float(row[3]),float(row[3])+float(row[4])))
    spans.sort()
    # The upstream overlap reader parses seven pieces from the string ID.
    # Current extract_xvectors IDs have six. Use the extractor's absolute sample-clock segments.
    learned = np.array([int(author.GetOverlapDecision(spans,clock[utt])) for utt in ids])
    parameters = []
    for p in range(2,21):
        _, gap, k, ratio = author.ComputeNMEParameters(matrix, p, 10)
        parameters.append(dict(neighbors=p, count=int(k)+1, gap=float(gap), ratio=float(ratio)))
    chosen = min(parameters, key=lambda r:r["ratio"])
    for name, vector in [("single",np.zeros_like(learned)),("estimated",learned)]:
        labels = author.NME_SpectralClustering_sklearn(matrix,vector,chosen["count"],chosen["neighbors"])
        author.SaveLabels({sid:ids},{sid:labels},str(folder/(sid+"."+name+".labels")))
    result = dict(parameters=parameters,chosen=chosen,windows=len(ids),predicted_overlap_windows=int(learned.sum()))
    print(sid, chosen, flush=True)
    return sid, result


def replay(args):
    front, folder = args.front.resolve(), args.output
    folder.mkdir(parents=True,exist_ok=False)
    expected = {sid+".Mix-Headset" for sid in json.loads(Path("configs/ami_test_roster.json").read_text())["sessions"]}
    indices = dict(line.split() for line in (front/"cossim/scores.scp").read_text().splitlines())
    ordered = {items[0]:items[1:] for line in (front/"cossim/spk2utt").read_text().splitlines() if (items:=line.split())}
    if set(indices)!=expected or set(ordered)!=expected:
        raise ValueError("Incomplete original test roster")
    receipts = json.loads((front/"receipt.json").read_text())
    for fname, value in receipts["embeddings"].items():
        if sha256_file(front/"xvectors"/fname) != value:
            raise ValueError(f"Changed original x-vectors in {fname}")
    original = Path("docs/rebuild/ami_ihm.json")
    meetings = json.loads(original.read_text())
    ls = json.loads(args.ls_receipt.read_text())["recordings"]
    if {r["session"] for r in meetings} != set(ls) or any(r["flac_sha256"] != ls[r["session"]]["audio_sha256"] for r in meetings):
        raise ValueError("Overlap detector and x-vector inputs differ")
    jobs = [(sid,indices[sid],ordered[sid],front,folder,args.overlap) for sid in sorted(expected)]
    if args.reverse:
        jobs.reverse()
    with ProcessPoolExecutor(args.workers) as pool:
        results = dict(pool.map(cluster,jobs))
    outputs = {}
    for mode in ("single","estimated"):
        dest=folder/(mode+".labels")
        dest.write_bytes(b"".join((folder/(sid+"."+mode+".labels")).read_bytes() for sid in sorted(expected)))
        rttm=folder/(mode+".rttm")
        subprocess.run([sys.executable,str(front/"diarization/make_rttm_ol.py"),"--rttm-channel","1",
                        str(front/"xvectors/segments"),str(dest),str(rttm)],check=True)
        outputs[mode]=sha256_file(rttm)
    sources = [front/"receipt.json",front/"cossim/spk2utt",front/"xvectors/segments",args.overlap,args.ls_receipt,
               front/"diarization/spec_clust_overlap.py",front/"diarization/make_rttm_ol.py",
               *sorted((front/"cossim").glob("scores.*.ark"))]
    (folder/"receipt.json").write_text(json.dumps(dict(meetings=results,output_sha256=outputs,
        source_sha256={str(p):sha256_file(p) for p in sources},
        scope="Paper x-vector frontend with original oracle SAD. Author's dense NME and overlap-constrained "
              "discretization on 16 meetings. Compare zero and frozen LS-EEND estimated overlap on original "
              "headset mix. Published overlap-detector weights not used."),indent=2)+"\n")


def verify_scores(args):
    folder, release = args.output, args.paper/"egs/ami"
    md_eval = args.paper/"libs/md-eval.pl"
    results = {}
    for mode in ("single","estimated","fusion_single","fusion_estimated"):
        wave = folder/(mode+".rttm")
        log = folder/(mode+("_score.log" if mode.startswith("fusion_") else ".log"))
        dscore = float(next(line.split()[3] for line in log.read_text().splitlines() if "OVERALL" in line))
        proc = subprocess.run(["perl","-I"+str(args.perl_lib),str(md_eval),"-c","0","-r",
                               str(release/"ref_rttm_test"),"-s",str(wave)],text=True,capture_output=True,check=True)
        (folder/(mode+"_nist.log")).write_text(proc.stdout)
        nist = float(re.findall(r"DIARIZATION ERROR =\s*([\d.]+)",proc.stdout)[-1])
        if abs(nist-dscore) > .01001:
            raise ValueError((mode,nist,dscore))
        results[mode] = dict(dscore_percent=dscore,original_md_eval_percent=nist,rttm_sha256=sha256_file(wave))
    source = json.loads((folder/"receipt.json").read_text())
    release_sc = float(next(line.split()[3] for line in (folder/"author_sc_score.log").read_text().splitlines() if "OVERALL" in line))
    data = dict(release_SC_DER=release_sc, conditions=results, meetings=len(source["meetings"]),
                ordered_windows=sum(v["windows"] for v in source["meetings"].values()),
                estimated_overlap_windows=sum(v["predicted_overlap_windows"] for v in source["meetings"].values()),
                reference_sha256=sha256_file(release/"ref_rttm_test"), md_eval_sha256=sha256_file(md_eval),
                perl_dependency_sha256=sha256_file(args.perl_lib/"Array/Utils.pm"),
                released_inputs_sha256={k:sha256_file(release/("rttm_test_"+k)) for k in ("rpn","sc","vb")},
                scope="Both fusion runs retain the released VB and RPN inputs. Only the SC input is rerun. "
                      "Frozen LS-EEND estimated overlap and original oracle SAD are distinct conditioning inputs.")
    with (folder/"comparison.json").open("x") as f:
        json.dump(data,f,indent=2)
        f.write("\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_subparsers(dest="mode",required=True)
    prepare=modes.add_parser("masks")
    for name in ("ls_receipt","posterior","output"):
        prepare.add_argument(name,type=Path)
    run=modes.add_parser("cluster")
    for name in ("front","ls_receipt","overlap","output"):
        run.add_argument(name,type=Path)
    run.add_argument("--workers",type=int,default=2)
    run.add_argument("--reverse",action="store_true")
    score=modes.add_parser("compare")
    for name in ("paper","perl_lib","output"):
        score.add_argument(name,type=Path)
    args=parser.parse_args()
    {"masks":masks,"cluster":replay,"compare":verify_scores}[args.mode](args)


if __name__ == "__main__":
    main()
