"""Run in one locked environment with CUDA hidden. Compose the official job configs only."""
import contextlib
import argparse
import hashlib
import importlib.metadata as md
import io
import json
import os
from pathlib import Path
import platform
import re
import runpy
import sys
from unittest.mock import patch


def main():
    from omegaconf import OmegaConf
    import torch

    request = json.loads(Path(sys.argv[1]).read_bytes())
    result = Path(sys.argv[2])
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and not torch.cuda.is_initialized()
    lock = Path(request["lock"]).read_text().splitlines()
    normalize = lambda s: re.sub(r"[-_.]+", "-", s).lower()
    expected = dict((normalize(k),v) for k,v in (line.split("==") for line in lock if "==" in line))
    versions = {normalize(d.metadata["Name"]):d.version for d in md.distributions()}
    if expected != versions or f"# python {platform.python_version()}" not in lock:
        raise ValueError("Installed versions or interpreter differ from the registered lock")
    site = Path(md.distribution("nemo-toolkit").locate_file("nemo"))
    configs = {}
    class Parsed(Exception):
        pass
    parse=argparse.ArgumentParser.parse_args
    for name,commands in request["commands"].items():
        cmd=commands["infer"]
        sys.argv = [request["script"], "--cfg", "job", *cmd[3:]]
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            runpy.run_path(request["script"],run_name="__main__")
        cfg = OmegaConf.create(stream.getvalue())
        for k,v in OmegaConf.from_dotlist(cmd[3:]).items():
            assert cfg[k]==v,(name,k,cfg[k],v)
        assert cfg.max_batch_dur == 36000 and cfg.batch_size == 32 and cfg.precision == "bf16"
        assert not cfg.async_streaming and not cfg.compile_encoder and cfg.bypass_postprocessing and cfg.use_lhotse
        assert cfg.collar == 0 and not cfg.ignore_overlap and cfg.random_seed is None and cfg.session_len_sec == -1
        assert Path(cfg.dataset_manifest).is_file() and Path(cfg.model_path).is_file()
        cfgdict = OmegaConf.to_container(cfg,resolve=True)
        for k in ("model_path","dataset_manifest","out_rttm_dir","out_preds_tensors"):
            cfgdict[k] = Path(cfgdict[k]).name
        configs[name] = hashlib.sha256(json.dumps(cfgdict,sort_keys=True).encode()).hexdigest()
        score=commands["score"]
        sys.argv=score[2:]
        def parse_only(parser):
            args=parse(parser)
            assert args.runs==[Path(score[-1])] and (args.runs[0]/"audio.jsonl").is_file()
            raise Parsed
        with patch.object(argparse.ArgumentParser,"parse_args",parse_only):
            try:
                runpy.run_path(score[2],run_name="__main__")
            except Parsed:
                pass
            else:
                raise RuntimeError("Scorer did not parse the expected directory")
    assert not torch.cuda.is_initialized()
    result.write_text(json.dumps(dict(python=platform.python_version(),package_count=len(versions),
        versions_sha256=hashlib.sha256(json.dumps(versions,sort_keys=True).encode()).hexdigest(),
        torch=torch.__version__,nemo=versions["nemo-toolkit"],site=str(site),configs=configs,
        native_batch_size=32,native_max_batch_dur=36000,score_commands_parsed=len(configs),cuda_initialized=False)))


if __name__ == "__main__":
    main()
