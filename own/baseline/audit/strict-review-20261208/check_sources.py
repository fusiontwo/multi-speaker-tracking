"""Check the target for each cell against locally pinned publisher tables and Figure 2 data."""
import hashlib
import json
import re
import runpy
from collections import Counter
from decimal import Decimal

from build import HERE, ROOT, read_csv

A = ROOT / ".artifacts"
sources = {}
for model in ("community", "nemotron"):
    sources[model + "-card"] = A / "models" / model / "README.md"
for model in ("diarizen", "dicow", "dixtral", "nemotron", "lseend", "spatex", "phasecoder"):
    sources[model] = A / "docs" / (model + ".txt")
text = {k: path.read_text().split("\n") for k, path in sources.items()}
figure_path = ROOT / "evidence/inputs/spatex-figure2-targets.json"
figure = json.loads(figure_path.read_text())
# Regenerate the magnitude means from the author Git object and verify the PDF hash.
assert runpy.run_path(str(ROOT/"tools/spatex_figure2.py"))["published"]() == {
    **figure, "signed": {k: {int(x):v for x,v in z.items()} for k,z in figure["signed"].items()},
    "magnitudes": {k: {int(x):v for x,v in z.items()} for k,z in figure["magnitudes"].items()},
}
records = []


def numbers(line):
    return re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])", line)


def verify(row, source, position, actual):
    if Decimal(actual) != Decimal(row["paper"]):
        raise ValueError((row["condition_id"], row["metric"], row["paper"], source, position, actual))
    records.append(dict(condition_id=row["condition_id"], metric=row["metric"], source=source, location=position, value=actual))


def check(model, line, cols, row):
    vals = numbers(text[model][line - 1])
    verify(row, model, line, vals[cols])


datasets = ["DIHARD III", "CALLHOME-Part2", "AliMeeting Test Near", "AliMeeting Test Far",
            "AMI Test MHM", "AMI Test SDM", "NOTSOFAR1 MHM", "NOTSOFAR1 SC"]
card_rows = {}
section = ""
for i, line in enumerate(text["nemotron-card"], 1):
    if line.startswith("#"):
        section = line.lstrip("#").strip()
    if section in datasets and line.startswith("| `Nemotron-3-Diarization`"):
        fields = [x.strip(" *") for x in line.strip("|").split("|")]
        card_rows[section, fields[1]] = i, fields[2:]
spatial = ["reference_scale_invariant_signal_noise_ratio_i", "reference_signal_noise_ratio_i", "pesq_nb",
           "stoi", "delta_IPD_mean", "delta_ITD_gccphat_mean", "delta_ILD_mean", "DOA_drift_deg", "Pres_at_5_percent"]
for row in read_csv(HERE/"metrics.csv"):
    model, ds, c, m = [row[k] for k in ("model", "dataset", "condition", "metric")]
    if model == "community":
        keys = "AISHELL AliMeeting IHM SDM AVA CALLHOME DIHARD Ego4D MSDWild RAMC REPERE VoxConverse".split()
        key = c.upper() if ds == "AMI test" else next(k for k in keys if ds.startswith(k))
        line = 84 + keys.index(key)
        verify(row, "community-card", line, text["community-card"][line-1].split("|")[3].strip())
    elif model == "nemotron":
        line, values = card_rows[ds, c]
        cols = ["DER_percent", "SCA_percent", "speaker_count_MAE"]
        if ds == "CALLHOME-Part2":
            cols = [f"DER_{n}_spk_percent" for n in range(2, 7)] + cols
        elif ds.startswith("NOTSOFAR"):
            cols = ["DER_3_4_spk_percent", "DER_5_7_spk_percent"] + cols
        elif ds == "DIHARD III":
            cols = ["DER_1_4_spk_percent", "DER_5_9_spk_percent"] + cols
        verify(row, "nemotron-card", line, values[cols.index(m)])
        if m == "DER_percent" and c != "0.64 s":
            check(model, {"30.4 s": 149, "1.04 s": 151, "0.32 s": 153}[c], -8 + datasets.index(ds), row)
    elif model == "diarizen":
        keys = ["AMI", "AISHELL", "AliMeeting", "NOTSOFAR", "MSDWild", "DIHARD", "RAMC", "VoxConverse"]
        check(model, 606 if "2-speaker" in c else 607, -9 + next(i for i,k in enumerate(keys) if ds.startswith(k)), row)
    elif model == "dicow":
        order = ["NOTSOFAR-1 Small-SDM", "AMI SDM", "AMI IHM-mix", "LibriSpeechMix 1 speaker",
                 "LibriSpeechMix 2 speakers", "LibriSpeechMix 3 speakers", "Libri2Mix both", "Libri2Mix clean",
                 "Libri3Mix both", "Libri3Mix clean"]
        check(model, 236 if c.startswith("oracle") else 242, -10 + order.index(ds), row)
    elif model == "dixtral":
        if ds == "NSF-QA eval":
            check(model, 219, -4 + ["content_accuracy","emotion_accuracy","gender_accuracy","ROUGE-L"].index(m), row)
        else:
            order = ["NOTSOFAR-1 Small-SDM","AMI SDM","LibriSpeechMix 1 speaker","LibriSpeechMix 2 speakers","LibriSpeechMix 3 speakers","Mixer 6 CH4"]
            check(model, 244, -6 + order.index(ds), row)
    elif model == "lseend":
        if ds.startswith("Sim"):
            check(model, 595, int(ds[3]), row)
        elif ds.startswith("CALLHOME"):
            check(model, 616, -6 + ([f"DER_{n}_spk_percent" for n in range(2,7)] + ["DER_percent"]).index(m), row)
        elif ds.startswith("DIHARD"):
            line = {("DIHARD II eval", False):595, ("DIHARD II eval", True):607,
                    ("DIHARD III eval", False):675, ("DIHARD III eval", True):686}[ds, "oracle" in c]
            check(model, line, -3 + ["DER_at_most_4_spk_percent","DER_at_least_5_spk_percent","DER_percent"].index(m), row)
        else:
            line = 701 if "oracle" in c else 696
            check(model, line, -2 if ds == "AMI dev" else -1, row)
    elif model == "phasecoder":
        if "task 3" in c:
            check(model, 491, 0, row)
        else:
            check(model, 443 if "1.5M" in c else 442, -6 + 2*["RSL2019 dev","RSL2019 test","LOCATA dev+eval"].index(ds) + (m=="Acc10_percent"), row)
    else:
        if row["source_table"] == "Figure 2":
            angle = c.split()[-2] if c.endswith(" deg") else "0"
            variant = "fixed-4" if "fixed-array training" in c else "variable-array"
            key = "DOA_drift_deg" if m == "DOA_drift_deg" else "SI_SNRi_dB"
            verify(row, "spatex-figure2", f"{variant}/{angle}/{key}", str(figure["magnitudes"][variant][angle][key]))
        elif row["source_table"] == "Table 1":
            check(model, 230 if c=="2–8 matched" else 235, -9 + spatial.index(m), row)
        elif row["source_table"] == "Table 2":
            check(model, 255, -4 + ["2–8 matched","2–8 unmatched","9–10 matched","9–10 unmatched"].index(c), row)
        else:
            line = 272 if "fixed-array training" in c else 271
            vals = numbers(text[model][line-1].split("4.57")[1])[:3]
            verify(row, model, line, vals[[spatial[0],"delta_IPD_mean","delta_ITD_gccphat_mean"].index(m)])

gemma_columns = [
    ("T1","azimuth MAE"), ("T1","elevation MAE"), ("T1","distance MAE"), ("T2","accuracy"),
    ("T3","mean WER"), ("T3","median WER"), ("T3","azimuth MAE"), ("T3","elevation MAE"), ("T3","distance MAE"),
    ("T4","accuracy"), ("T4","mean WER"), ("T4","median WER")]
for r in read_csv(ROOT/"FINAL_GEMMA_METRICS.csv"):
    row = dict(condition_id="gemma/" + r["dataset"] + "/" + r["task"], metric=r["metric"], paper=r["paper_value"])
    check("phasecoder", 584 if r["dataset"]=="Synthetic" else 593, gemma_columns.index((r["task"], r["metric"])), row)

assert len({(r["condition_id"],r["metric"]) for r in records}) == 283+24
assert len(records) == 283+24+24
sources["spatex-figure2"] = figure_path
receipt = dict(sources={k:dict(path=str(p.relative_to(ROOT)), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                        for k,p in sources.items()}, checks=records)
(HERE/"source-check.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=1)+"\n")
print(dict(Counter(r["source"] for r in records)))
