"""Re-audit (independent): what the release's eval data path does under `torchrun --nproc-per-node=8` vs one process.

Runs the INSTALLED transformers Seq2SeqTrainer.evaluate / accelerate data path of a DiCoW official environment on CPU (gloo),
with a dummy map-style dataset of N items, per_device_eval_batch_size 2, dataloader_num_workers 2, prefetch_factor 1 (as DiCoW's
configs), default TrainingArguments otherwise (DiCoW sets no sampler / drop_last / group_by_length / accelerator_config).
Only prediction_step is replaced: it records which items formed each per-rank batch and returns per item (idx, partner idx,
padded batch length) as 'predictions' and idx as 'labels'. compute_metrics then applies the release's first-occurrence rule
(src/utils/evaluation.py:256-276) to the gathered predictions, exactly as compute_longform_metrics does on the main process.

    CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 <env>/bin/python -B -m torch.distributed.run --standalone --nproc-per-node=8 \
        launcher_sim_trainer.py N OUT.json
    CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 <env>/bin/python -B launcher_sim_trainer.py N OUT.json     (one process)
No GPU, writes only OUT.json, OUT.rank<k>.json and a temporary output_dir given by $SIM_TMP.
"""
import json
import os
import sys

import torch
from torch.utils.data import Dataset
from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments

N = int(sys.argv[1])
OUT = sys.argv[2]
TMP = os.environ.get('SIM_TMP', '/tmp')


class Items(Dataset):  # map-style, one item per (cut, speaker), variable length (so padding depends on the partner)
    def __len__(self):
        return N

    def __getitem__(self, idx):
        length = 3 + (idx * 7919) % 11
        return {'input_features': torch.full((length,), float(idx)), 'labels': torch.tensor([idx])}


def collate(batch):
    longest = max(len(b['input_features']) for b in batch)
    idx = [int(b['labels'][0]) for b in batch]
    feats = torch.stack([torch.nn.functional.pad(b['input_features'], (0, longest - len(b['input_features'])), value=-1.0) for b in batch])
    partner = [[j for j in idx if j != i][0] if len(idx) > 1 else -1 for i in idx]
    return {'input_features': feats, 'labels': torch.tensor([[i] for i in idx]), 'partner': torch.tensor(partner)}


class Dummy(torch.nn.Module):
    main_input_name = 'input_features'

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Linear(1, 1)


class T(Seq2SeqTrainer):
    batches = []
    states = []  # (end_of_dataloader, remainder) seen by gather_for_metrics at each step

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None, **kw):
        idx = inputs['labels'][:, 0]
        self.batches.append(idx.tolist())
        gs = self.accelerator.gradient_state
        self.states.append([gs.end_of_dataloader, gs.remainder])
        width = torch.full_like(idx, inputs['input_features'].shape[1])
        preds = torch.stack([idx, inputs['partner'], width], dim=1)
        return None, preds, inputs['labels']


gathered = {}


def metrics(pred):
    p, l = pred.predictions, pred.label_ids
    seen, kept, dropped = set(), [], []
    for row, lab in zip(p.tolist(), l.tolist()):
        if all(x == -100 for x in lab):
            continue
        if lab[0] in seen:  # release: "In DDP setup sampler can return the same session multiple times"
            dropped.append(row)
            continue
        seen.add(lab[0])
        kept.append(row)
    gathered.update(n_gathered=len(p), kept=kept, dropped_duplicates=dropped)
    return {'kept': len(kept)}


args = Seq2SeqTrainingArguments(output_dir=f'{TMP}/sim-out', per_device_eval_batch_size=2, dataloader_num_workers=2,
                                dataloader_prefetch_factor=1, dataloader_pin_memory=False, report_to=[], use_cpu=True,
                                remove_unused_columns=False, predict_with_generate=True)
trainer = T(model=Dummy(), args=args, data_collator=collate, eval_dataset=Items(), compute_metrics=metrics)
dl = trainer.get_eval_dataloader()
gather_log = []
_orig_gather = trainer.gather_function


def logged_gather(x, *a, **k):  # records the shapes before/after the release's gather_for_metrics (diagnostic only)
    y = _orig_gather(x, *a, **k)
    gather_log.append([list(x.shape), list(y.shape)])
    return y


trainer.gather_function = logged_gather
view = dict(world_size=args.world_size, process_index=args.process_index, eval_batch_size=args.eval_batch_size,
            dataloader_class=type(dl).__name__, batch_sampler_class=type(dl.batch_sampler).__name__,
            even_batches=getattr(dl.batch_sampler, 'even_batches', None), split_batches=getattr(dl.batch_sampler, 'split_batches', None),
            drop_last=getattr(dl.batch_sampler, 'drop_last', None), total_batch_size=getattr(dl, 'total_batch_size', None),
            group_by_length=args.group_by_length, eval_do_concat_batches=args.eval_do_concat_batches,
            batch_eval_metrics=args.batch_eval_metrics, use_legacy_prediction_loop=args.use_legacy_prediction_loop)
trainer.evaluate()
rank = args.process_index
with open(f'{OUT}.rank{rank}.json', 'w') as f:
    json.dump(dict(view=view, batches=T.batches, gradient_state=T.states, gather_shapes=gather_log), f)
if rank == 0:
    import transformers, accelerate
    with open(OUT, 'w') as f:
        json.dump(dict(N=N, transformers=transformers.__version__, accelerate=accelerate.__version__, torch=torch.__version__,
                       python=sys.executable, view=view, **gathered), f)
