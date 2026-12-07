"""Compare full singleton/paired outputs before and after applying the native valid-frame mask."""
from pathlib import Path
import hashlib
import json

here=Path(__file__).resolve().parent
def read(path):
    return json.loads(path.read_bytes())

def load(series,view):
    folder=here/series/"cross_and_linear"/view
    uid="sdm_MTG_32346_sc_plaza_0"
    transcript,=[path for path in folder.rglob("tcp_wer_hyp.json") if path.parent.name==uid]
    return (read(folder/"full-tokens.json")["tokens"],read(folder/"forced-window.json"),
            [row for row in read(transcript) if str(row["speaker"])=="3"])

def compare(s,p):
    a,b=s[1],p[1]
    assert a["seek"]==b["seek"] and a["prompt"]==b["prompt"]
    return dict(tokens_equal=s[0][0]==p[0][0],tokens=[len(s[0][0]),len(p[0][0])],
                differing_token_ids=[i for i,(x,y) in enumerate(zip(s[0][0],p[0][0])) if x!=y],
                segments_equal=s[2]==p[2],segments=[len(s[2]),len(p[2])],
                features_equal=a["features_sha256"]==b["features_sha256"],
                encoder_equal=a["steps"][0]["encoder_sha256"]==b["steps"][0]["encoder_sha256"],
                speaker_mask_equal=a["stno_mask_sha256"]==b["stno_mask_sha256"])

if __name__=="__main__":
    before=[load("dicow-residual",view) for view in ("single","pair")]
    after=[load("dicow-mask",view) for view in ("single","pair")]
    assert before[1][0]==after[1][0] and before[1][2]==after[1][2]
    prefix=compare(*before)
    assert prefix["differing_token_ids"]==[572] and not prefix["features_equal"]
    result=dict(before=prefix,after=compare(*after),paired_target_and_partner_unchanged=True,
                mask_counts=[r[1]["attention_frames"] for r in after],
                padded_nonzero=[r[1]["pad_nonzero"] for r in after],
                valid_features_equal=after[0][1]["valid_features_sha256"]==after[1][1]["valid_features_sha256"],
                source_sha256=hashlib.sha256((here.parents[1]/"research_baseline/inference/dicow_recording.py").read_bytes()).hexdigest())
    dest=here/"dicow-mask/comparison.json"
    pending=dest.with_suffix(".pending")
    pending.write_text(json.dumps(result,indent=1)+"\n")
    pending.replace(dest)
