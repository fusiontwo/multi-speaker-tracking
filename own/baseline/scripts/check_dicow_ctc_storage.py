"""Compare the release decoder with candidate-sized storage on a fixed beam trace."""
import argparse
import importlib
from pathlib import Path
import sys
import types

import torch

from baselines.dicow.ctc_storage import load_decoder


class Tokens:
    upper_cased_tokens = {3: 5}
    prefix_tokens = [1]

    def get_vocab(self):
        return {"<|0.00|>": 95}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    args = parser.parse_args()
    weights = args.weights.resolve()
    for name in ("original_decoder", "candidate_decoder"):
        package = types.ModuleType(name)
        package.__path__ = [str(weights)]
        sys.modules[name] = package
    load_decoder("candidate_decoder", weights)
    classes = [importlib.import_module(p+".decoding").CTCRescorerLogitsProcessor
               for p in ("original_decoder", "candidate_decoder")]
    torch.manual_seed(2345)
    dev = args.device
    logits = torch.randn(10, 37, 103, device=dev)
    engines = [c(logits, torch.tensor([37]*10, device=dev), 102, 0, 2, 1, Tokens(), 0, .2, 5,
                 ctc_tokens_to_score=11) for c in classes]
    for engine in engines:
        engine.tmp_ctc_states.fill_(-13.)
    ids = torch.full((10, 1), 1, device=dev)
    beam = torch.tensor([1, 1, 4, 3, 0, 7, 9, 9, 6, 5], device=dev)
    for step in range(9):
        scores = torch.randn(10, 102, device=dev)
        outputs = [engine(ids, scores) for engine in engines]
        for a, b in (outputs, [e.tmp_ctc_states for e in engines], [e.tmp_ctc_scores for e in engines]):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        best = outputs[0][beam].argmax(-1)
        # Native generation removes completed beams. Exercise a finished row on the final step.
        best[best==2] = 98
        best[1] = 97
        if step == 7:
            best[8] = 2
        for engine in engines:
            engine.update_state(best, beam)
        torch.testing.assert_close(engines[0].ctc_state_prev, engines[1].ctc_state_prev, atol=0, rtol=0)
        ids = torch.cat([ids[beam], best[:, None]], dim=1)
    print("Exact agreement over nine steps,", 9 * outputs[0].numel(), "token scores and",
          engines[0].tmp_ctc_states.numel(), "state entries per step on", dev)


if __name__ == "__main__":
    main()
