"""Negative contract tests and a hand-checkable meeting-cluster bootstrap."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import score

class TestStatistics(unittest.TestCase):
    def test_weighted_cluster_bootstrap_and_unrated(self):
        # One one-row meeting has an error, the three-row meeting has none.
        df=pd.DataFrame({"meeting_id":["a","b","b","b"],"all":1,"spatial_ambiguity":[1,0,0,0],
            "short_utterances":[0,1,1,0],"linguistic_ambiguity_proxy":np.nan,
            "L":[1,0,0,0],"S":[0,0,0,0],"V":[0,0,0,0]})
        with tempfile.TemporaryDirectory() as tmp, patch.object(score,"OUT",Path(tmp)):
            score.stats(df)
            t=pd.read_csv(Path(tmp)/"metrics.csv").set_index(["group","model"])
            all_l=t.loc["All","L"]
            self.assertEqual((all_l.sae,all_l.low,all_l.high),(25,0,100))
            self.assertTrue(np.isnan(t.loc[("Linguistic Ambiguity (proxy)","L"),"sae"]))
            self.assertEqual(t.loc[("Spatial Ambiguity","L"),"delta_pp"],75)
            self.assertLess(t.loc[("Spatial Ambiguity","L"),"bootstrap_valid"],10000)

class TestPairing(unittest.TestCase):
    def test_status_denominator_and_missing_rows(self):
        import hashlib,json
        digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);m=root/"manifests";out=root/"results";out.mkdir();m.mkdir()
            df=pd.DataFrame([["m","u1",0.,1.,1.,"A"],["m","u2",2.,3.,1.,"B"]],columns=score.KEY+["speaker"])
            df.to_csv(m/"evaluation.csv",index=False)
            df[score.IDS].to_csv(m/"subsets.csv",index=False)
            for code,folder in score.MODELS.items():
                d=root/folder; (d/"results").mkdir(parents=True);(d/"configs").mkdir();(m/code).mkdir()
                cfg=d/"configs/model.json";cfg.write_text("{}")
                pred=df[score.KEY].copy()
                pred["predicted_speaker"]=["A","B"];pred["inference_status"]=["ok","inference_error"];pred["inference_time"]=.1
                pred.to_csv(d/"results/predictions.csv",index=False)
                files={}
                for name in ["enrollment.csv","evaluation.csv"]:
                    path=m/code/name;path.write_text("projection");files[name]=digest(path)
                receipt={"mode":"full","total":2,"inputs":files,"code":{},"config_sha256":digest(cfg),
                         "predictions_sha256":digest(d/"results/predictions.csv")}
                (d/"results/receipt.json").write_text(json.dumps(receipt))
            flags=df[score.IDS].assign(linguistic_ambiguity_proxy=[0,1])
            with patch.multiple(score,M=m,ROOT=root,OUT=out),patch.object(score,"validate"),patch.object(score,"load_membership",return_value=flags):
                actual=score.merged()
                self.assertEqual(actual.L.tolist(),[False,True])
                path=d/"results/predictions.csv"
                for variant in [pred.iloc[:1],pred.iloc[[0,0]],pred.assign(end_time=[1.,3.1])]:
                    variant.to_csv(path,index=False)
                    receipt["predictions_sha256"]=digest(path)
                    (d/"results/receipt.json").write_text(json.dumps(receipt))
                    with self.assertRaises((AssertionError,pd.errors.MergeError)):score.merged()
