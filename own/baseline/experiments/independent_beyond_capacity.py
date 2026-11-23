"""Test the corrected trainer on three known 32 s supervision pairs, in memory only."""
import json

import torch

from baselines.beyond_der.run import load_checkpoint
from baselines.beyond_der.train import physical_batch_backward
from evaluation.io import digest
from experiments.independent_paths import AUDIT
from experiments.method_audit_beyond import W, evaluate, prepare


def main():
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    _, frontend, _ = load_checkpoint(W['ta'], 'cpu')
    data, sources = prepare(frontend)
    results = {}
    for architecture, path in W.items():
        torch.manual_seed(20261123)
        generator = torch.Generator().manual_seed(20261123)
        model, _, _ = load_checkpoint(path, 'cuda')
        optimizer = torch.optim.Adam(model.parameters(), lr=.0002)
        hybrid = architecture == 'ta'
        settings = dict(alpha=2 if hybrid else 1, reduction='speaker' if hybrid else 'duration',
                        objective='hybrid' if hybrid else 'baseline', pit_domain='first_reference_count')
        history = []
        consecutive = 0
        for step in range(361):
            if step % 20 == 0:
                scores = evaluate(model, data, architecture)
                history.append(dict(step=step, clips=scores))
                passes = all(r['count'] == r['reference'] and r['DER'] <= .05 for r in scores)
                consecutive = consecutive + 1 if passes else 0
                if consecutive == 2 or step == 360:
                    break
            model.train()
            optimizer.zero_grad(set_to_none=True)
            physical_batch_backward(model, data, settings, generator)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
        results[architecture] = dict(weight=digest(path), settings=settings, passed=consecutive==2,
                                     scores=history)
        print(architecture, step, [(r['count'],r['DER']) for r in scores], flush=True)
    (AUDIT/'beyond_capacity.json').write_text(json.dumps(dict(clips=sources, seed=20261123,
        max_steps=360, lr=.0002, weights_saved=False, results=results),indent=2))


if __name__=='__main__':
    main()
