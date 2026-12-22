"""Read the actual backend source as syntax only. Never import model packages."""

import ast
from pathlib import Path
import unittest


def definition(path, *names):
    node = ast.parse(Path(path).read_text())
    for name in names:
        node = next(n for n in node.body if getattr(n, "name", None) == name)
    return node


def call(node, name):
    calls = [
        n
        for n in ast.walk(node)
        if isinstance(n, ast.Call) and ast.unparse(n.func) == name
    ]
    if len(calls) != 1:
        raise AssertionError(f"expected a single {name} call")
    return calls[0]


def bind(node, invocation):
    """Verify positional and named arguments for these non-variadic local APIs."""
    args = node.args
    pos = [a.arg for a in args.args]
    if pos and pos[0] == "self":
        pos.pop(0)
    names = pos + [a.arg for a in args.kwonlyargs]
    required = set(pos[: len(pos) - len(args.defaults)])
    required.update(
        a.arg for a, d in zip(args.kwonlyargs, args.kw_defaults) if d is None
    )
    provided = pos[: len(invocation.args)] + [k.arg for k in invocation.keywords]
    if (
        len(invocation.args) > len(pos)
        or len(set(provided)) != len(provided)
        or not required <= set(provided) <= set(names)
    ):
        raise AssertionError(f"{node.name} does not accept {provided}")


class LocalSources(unittest.TestCase):
    def test_nemo_bridge(self):
        local = "models/nemo.py"
        base = Path("../../baseline/models/nemotron/source/nemo/collections/asr")
        observe = definition("v15/adapters.py", "Backend", "observe")
        step = definition(local, "Nemotron", "step")
        bind(step, call(observe, "self.f.nemo.step"))
        bind(
            definition(
                base / "models/sortformer_diar_models.py",
                "SortformerEncLabelModel",
                "forward_streaming_step",
            ),
            call(step, "self.m.forward_streaming_step"),
        )
        bind(
            definition(
                base / "modules/sortformer_modules.py",
                "SortformerModules",
                "init_streaming_state",
            ),
            call(definition(local, "Nemotron", "init"), "self.s.init_streaming_state"),
        )
        buffers = next(
            n.value
            for n in definition(local).body
            if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "BUFFERS"
        )
        self.assertEqual(ast.literal_eval(buffers)["0.32"], (3, 1))

    def test_phase_bridge(self):
        phase = definition("v15/adapters.py", "Frozen", "phase")
        for name in ["geometry", "patches"]:
            bind(definition("models/phase.py", name), call(phase, name))
        encode = call(phase, "self.pc.encode")
        bind(definition("models/phase.py", "PhaseCoder", "encode"), encode)
        pc = Path("../../baseline/models/phasecoder/source/phasecoder_jax")
        evaluator = definition(pc / "checkpoint_utils.py", "eval_step")
        self.assertEqual(
            [v.id for v in evaluator.body[-1].value.elts],
            ["azimuth", "distance", "elevation", "embeddings"],
        )
        original = definition(pc / "phasecoder_model.py", "PhasecoderModel", "__call__")
        self.assertEqual(
            ast.unparse(call(original, "jnp.repeat").args[1]), "num_frames"
        )
        self.assertEqual(len(encode.args), 2)
        self.assertFalse(encode.keywords)
        self.assertFalse(
            ast.literal_eval(
                definition("models/phase.py", "PhaseCoder", "encode").args.defaults[0]
            )
        )
