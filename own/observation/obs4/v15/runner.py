"""Explicitly authorized file replay. No device polling, auto-resume or job scheduling."""

import json
from dataclasses import asdict, replace
from pathlib import Path

from .core import Config, Engine


def configure(cfg, name, synth):
    opts = cfg["stream"] | cfg["variants"][name]
    if synth:
        opts |= cfg["synthetic_array"]
        if cfg["variants"][name].get("held") == []:
            opts["held"] = []
    c = Config(**opts)
    c.groups(8 if synth else 16)
    return c


def validate(cfg):
    if set(cfg["stages"]) != {f"E{i}" for i in range(6)}:
        raise ValueError("invalid stage set")
    if type(cfg.get("allow_experiments")) is not bool:
        raise ValueError("invalid lock")
    for stage in [f"E{i}" for i in range(6)]:
        if not cfg["stages"][stage] or len(set(cfg["stages"][stage])) != len(
            cfg["stages"][stage]
        ):
            raise ValueError("empty or duplicate comparisons")
        for name in [*cfg["stages"][stage], "s0"]:
            for synth in (True, False):
                c = configure(cfg, name, synth)
                if c.ref != configure(cfg, "s0", synth).ref:
                    raise ValueError("inconsistent reference microphone")
    for k in ("epochs", "train", "dev", "test"):
        if type(cfg["training"][k]) is not int or cfg["training"][k] <= 0:
            raise ValueError(k)
    for k in ("learning_rate", "positive_weight"):
        import math

        if not 0 < cfg["training"][k] < math.inf:
            raise ValueError(k)


def preflight(root, cfg, stages, synth):
    """Fail before loading any model or producing partial baselines."""
    builtins = {"off", "probe", "activity", "simple"}
    missing = set()
    trained = False
    for optional in ("speaker_encoder", "neural"):
        if cfg.get(optional) and not Path(cfg[optional]).is_file():
            missing.add(cfg[optional])
    for stage in stages:
        for name in [*cfg["stages"][stage], "s0"]:
            c = configure(cfg, name, synth)
            trained |= c.detector not in builtins
            if (
                c.detector not in builtins
                and not (root / (c.detector + ".pt")).is_file()
            ):
                missing.add(c.detector + ".pt")
            if c.context in ("text", "shuffle"):
                for path in (
                    Path(cfg["asr_python"]),
                    Path(cfg["asr_model"]).expanduser() / "model.bin",
                ):
                    if not path.is_file():
                        missing.add(str(path))
    if (
        trained
        and (root / "training.json").exists()
        and not (root / "training_complete.json").is_file()
    ):
        missing.add("training_complete.json")
    if missing:
        raise FileNotFoundError("Required files: " + ", ".join(sorted(missing)))


def splits(cfg):
    from data.scenes import manifest

    from .metrics import split_check

    d = {}
    for s in ("train", "dev", "test"):
        n = cfg["training"][s]
        d[s] = manifest("synth", s)[:n]
        if len(d[s]) != n or n < 1:
            raise ValueError("split length")
    split_check(
        (s, key, 0, 1)
        for s, rows in d.items()
        for row in rows
        for key in row["sha"] + row["spk"]
    )
    return d


def replay(path, c, backend, xyz, source, utility, asr, neural, speaker):
    from .io import Writer, arrivals

    e = Engine(
        c,
        backend,
        xyz,
        path.name,
        utility=utility,
        asr=asr,
        neural=neural,
        speaker=speaker,
    )
    out = Writer(path)
    try:
        for args in arrivals(source, c.paced):
            for p in e.push(*args):
                out.commit(p)
        for p in e.flush():
            out.commit(p)
    finally:
        out.close()
    (path / "complete.json").write_text(json.dumps(asdict(c)))


def infer(root, cfg, name, items, dest, frozen, synth, paced, args):
    from models.spatial import UMA

    from .adapters import Backend, SpeakerEncoder
    from .asr import Mailbox
    from .io import n01
    from .net import estimator, load_head
    from .spatial import NeuralMask

    c = replace(configure(cfg, name, synth), paced=paced)
    speaker = (
        SpeakerEncoder(cfg["speaker_encoder"], frozen.device)
        if cfg.get("speaker_encoder")
        else None
    )
    model = load_head(root, c, c.detector, frozen.device)
    policy = None
    if c.policy in ("adaptive", "unbounded"):
        if (root / "utility.pt").exists():
            policy = estimator(
                load_head(root, c, "utility", frozen.device), frozen.device
            )
    neural = NeuralMask(cfg["neural"], frozen.device) if cfg.get("neural") else None
    asr = (
        Mailbox(
            cfg["asr_python"],
            str(Path(cfg["asr_model"]).expanduser()),
            args.config,
            args.execute,
        )
        if c.context in ("text", "shuffle")
        else None
    )
    try:
        for row in items:
            quality = {}
            if synth:
                from data.scenes import render

                scene = render(row, fixed_gain=True, reference=c.ref)
                xyz = scene["xyz"]
                wave = scene["x"].astype("f")
                source = ((i, wave[i : i + 160]) for i in range(0, len(wave), 160))
            else:
                xyz = UMA
                source = n01(cfg["n01"], quality, c.held, c.ref)
            path = dest / name / row["id"]
            replay(
                path,
                c,
                Backend(c, frozen, xyz, model),
                xyz,
                source,
                policy,
                asr,
                neural,
                speaker,
            )
            (path / "input.json").write_text(json.dumps(quality))
    finally:
        if asr:
            asr.close()


def execute(args, cfg):
    from .cli import authorize

    authorize(cfg, args.execute)
    root = args.run
    if args.task == "export-device":
        from .dsp.reference import save

        root.mkdir(parents=True)
        save(root)
        return
    validate(cfg)
    if args.task == "train":
        from .adapters import Frozen
        from .training import train

        data = splits(cfg)
        root.mkdir(parents=True)
        (root / "training.json").write_text(json.dumps(cfg, indent=2))
        train(root, cfg, configure(cfg, "full", True), Frozen(cfg["device"]), data)
        (root / "training_complete.json").write_text(json.dumps(cfg["training"]))
        return
    synth = args.dataset == "synth"
    items = splits(cfg)["test"] if synth else [dict(id="N01_A1")]
    stages = list(cfg["stages"]) if args.stage == "all" else [args.stage]
    if args.task != "score":
        preflight(root, cfg, stages, synth)
        for stage in stages:
            paced = args.task == "benchmark" or stage == "E5"
            dest = root / args.dataset / (stage + ("_paced" if paced else ""))
            if dest.exists():
                raise FileExistsError(dest)
    frozen = None
    for stage in stages:
        paced = args.task == "benchmark" or stage == "E5"
        dest = root / args.dataset / (stage + ("_paced" if paced else ""))
        names = list(dict.fromkeys(["s0", *cfg["stages"][stage]]))
        if (
            args.task == "score"
            and not dest.exists()
            and (root / args.dataset / (stage + "_paced")).exists()
        ):
            dest = root / args.dataset / (stage + "_paced")
        if args.task != "score":
            from .adapters import Frozen

            dest.mkdir(parents=True)
            (dest / "protocol.json").write_text(json.dumps(cfg, indent=2))
            if frozen is None:
                frozen = Frozen(cfg["device"])
            for name in names:
                infer(root, cfg, name, items, dest, frozen, synth, paced, args)
        if args.task in ("score", "suite", "benchmark"):
            from .score import evaluate

            if json.loads((dest / "protocol.json").read_text()) != cfg:
                raise ValueError("protocol mismatch")
            evaluate(dest, items, names, synth, cfg)
