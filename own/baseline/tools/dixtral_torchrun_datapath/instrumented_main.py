"""Run the official Dixtral evaluation entry (src/main.py) with only the model replaced by a recording stub.

Launched by check.py, either under `torchrun --nproc-per-node=8` or as one plain process. See check.py for the protocol.
What is changed, all in this process's memory and nothing on disk:
- DixtralForConditionalGeneration.from_pretrained returns StubDixtral: no weights are read (safetensors loaders raise if
  called). StubDixtral keeps the real DixtralConfig and the checkpoint's generation_config.json, and its generate() hashes
  every tensor it receives and returns one dummy word per row. The word is a function of the batch's input hash and the
  row's slot, so a final hypothesis file shows which batch composition produced it.
- Observers that record and then call the original unchanged: Trainer.get_eval_dataloader (sampler facts and this rank's
  batch indices), CustomTrainer.prediction_step (the IDs decoded from `idxs` and the hash of every collated tensor) and
  train.compute_longform_metrics (on the main process: the gathered rows in order, before the official aggregation).
Tokenizer, processor, feature extractor, dataset, collator, Trainer, Accelerate and the scoring code are the official ones.
"""
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import time

SRC = Path(os.environ['DATAPATH_OFFICIAL_SRC'])
RECORDS = Path(os.environ['DATAPATH_RECORDS'])
RANK = int(os.environ.get('RANK', '0'))
RECORDS.mkdir(parents=True, exist_ok=True)

import safetensors  # noqa: E402
import safetensors.torch  # noqa: E402


def _no_weights(*args, **kwargs):
    raise RuntimeError(f'instrumented run must not read weights: {args[:1]}')


safetensors.torch.load_file = _no_weights
safetensors.torch.safe_open = _no_weights
safetensors.safe_open = _no_weights

import torch  # noqa: E402
from transformers import GenerationConfig, Trainer  # noqa: E402

from models.dixtral.modeling_dixtral import DixtralForConditionalGeneration  # noqa: E402
from utils.trainers import CustomTrainer  # noqa: E402
import train  # noqa: E402

STATE = dict(step=0, generate_calls=0, current=None)
HEX = dict(zip('0123456789abcdef', 'ghijklmnopqrstuv'))


def tensor_desc(t):
    t = t.detach().cpu().contiguous()
    data = t.view(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b''
    return dict(shape=list(t.shape), dtype=str(t.dtype), sha256=hashlib.sha256(data).hexdigest())


def desc_hash(desc):
    return hashlib.sha256(json.dumps(desc, sort_keys=True).encode()).hexdigest()


def append(name, record):
    with (RECORDS/name).open('a') as stream:
        stream.write(json.dumps(record)+'\n')


class StubDixtral(torch.nn.Module):
    main_input_name = 'input_features'

    def __init__(self, config, model_id):
        super().__init__()
        self.config = config
        self.generation_config = GenerationConfig.from_pretrained(model_id)
        self.anchor = torch.nn.Parameter(torch.zeros(1))

    @property
    def device(self):
        return self.anchor.device

    @property
    def dtype(self):
        return self.anchor.dtype

    def set_tokenizer(self, tokenizer):
        self.tokenizer = tokenizer

    def can_generate(self):
        return True

    def forward(self, *args, **kwargs):
        raise RuntimeError('the stub forward must not be called in decode-only evaluation')

    def generate(self, **kwargs):
        tensors = {k: tensor_desc(v) for k, v in sorted(kwargs.items()) if torch.is_tensor(v)}
        others = {k: repr(v) for k, v in sorted(kwargs.items()) if not torch.is_tensor(v)}
        batch_hash = desc_hash(tensors)
        rows = kwargs['input_ids'].shape[0]
        words = ['zq' + ''.join(HEX[c] for c in batch_hash[:14]) + 'y' + 'ghijklmnop'[slot] for slot in range(rows)]
        ids = [self.tokenizer.encode(w, add_special_tokens=False) for w in words]
        for w, i in zip(words, ids):
            assert self.tokenizer.decode(i, skip_special_tokens=True).strip() == w, (w, i)
        pad = self.generation_config.pad_token_id
        out = torch.full((rows, max(map(len, ids))), pad, dtype=torch.long)
        for r, i in enumerate(ids):
            out[r, :len(i)] = torch.tensor(i)
        STATE['generate_calls'] += 1
        STATE['current'] = dict(model_inputs=tensors, model_inputs_sha256=batch_hash, generate_kwargs=others,
                                dummy_hypotheses=words, model_dtype=str(self.anchor.dtype), model_device=str(self.anchor.device))
        return out


def stub_from_pretrained(cls, model_id, config=None, **kwargs):
    append(f'rank-{RANK}-events.jsonl', dict(event='from_pretrained replaced by stub', model_id=str(model_id),
                                              kwargs={k: repr(v) for k, v in kwargs.items()}, config_class=type(config).__name__))
    return StubDixtral(config, model_id)


DixtralForConditionalGeneration.from_pretrained = classmethod(stub_from_pretrained)


def cut_speaker(dataset, idx):
    # Index -> (cut, speaker) as TS_ASR_Dataset.__getitem__ maps it (src/data/local_datasets.py:369-373), without audio.
    import numpy as np
    cut_index = np.searchsorted(dataset.to_index_mapping, idx, side='right')
    cut = dataset.cset[cut_index]
    spks = dataset.get_cut_spks(cut)
    return f'{cut.id},{spks[(idx - dataset.to_index_mapping[cut_index]) % len(spks)]}'


def observed_get_eval_dataloader(self, eval_dataset=None):
    dataloader = Trainer.get_eval_dataloader(self, eval_dataset)
    dataset = dataloader.dataset
    batch_sampler = dataloader.batch_sampler
    inner = getattr(batch_sampler, 'batch_sampler', batch_sampler)
    acc = self.accelerator
    batches = [list(map(int, b)) for b in batch_sampler]
    info = dict(rank=RANK, world_size=self.args.world_size, process_index=self.args.process_index,
                distributed_type=str(acc.distributed_type), num_processes=acc.num_processes,
                backend=torch.distributed.get_backend() if torch.distributed.is_initialized() else None,
                trainer_eval_sampler=type(self._get_eval_sampler(dataset)).__name__,
                dataloader_class=type(dataloader).__name__, batch_sampler_class=type(batch_sampler).__name__,
                inner_batch_sampler_class=type(inner).__name__, inner_sampler_class=type(getattr(inner, 'sampler', None)).__name__,
                shard=dict(num_processes=getattr(batch_sampler, 'num_processes', None),
                           process_index=getattr(batch_sampler, 'process_index', None),
                           even_batches=getattr(batch_sampler, 'even_batches', None),
                           split_batches=getattr(batch_sampler, 'split_batches', None),
                           drop_last=getattr(batch_sampler, 'drop_last', None),
                           batch_size=getattr(batch_sampler, 'batch_size', None)),
                accelerator=dict(even_batches=acc.even_batches, split_batches=acc.split_batches,
                                 dispatch_batches=acc.dispatch_batches, use_seedable_sampler=acc.use_seedable_sampler,
                                 device_placement=acc.device_placement),
                dataset_class=type(dataset).__name__, dataset_length=int(len(dataset)), len_dataloader=len(dataloader),
                total_batch_size=dataloader.total_batch_size, num_workers=dataloader.num_workers,
                prefetch_factor=dataloader.prefetch_factor, eval_batch_size=self.args.eval_batch_size,
                eval_accumulation_steps=self.args.eval_accumulation_steps, ddp_timeout=self.args.ddp_timeout,
                tokenizer_class=type(self.processing_class).__name__, tokenizer_padding_side=self.processing_class.padding_side,
                tokenizer_pad_token_id=self.processing_class.pad_token_id,
                sampler_batches=batches, sampler_batch_items=[[cut_speaker(dataset, i) for i in b] for b in batches])
    (RECORDS/f'rank-{RANK}-dataloader.json').write_text(json.dumps(info)+'\n')
    return dataloader


CustomTrainer.get_eval_dataloader = observed_get_eval_dataloader
original_prediction_step = CustomTrainer.prediction_step


def observed_prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None, **gen_kwargs):
    tok = self.processing_class
    gs = self.accelerator.gradient_state
    record = dict(rank=RANK, step=STATE['step'], unix=time.time(),
                  items=[s.strip() for s in tok.batch_decode(inputs['idxs'], skip_special_tokens=True)],
                  collated={k: tensor_desc(v) for k, v in sorted(inputs.items()) if torch.is_tensor(v)},
                  non_tensor_keys=sorted(k for k, v in inputs.items() if not torch.is_tensor(v)),
                  attention_lengths=inputs['attention_mask'].sum(-1).tolist(), input_ids_width=inputs['input_ids'].shape[-1],
                  end_of_dataloader=bool(gs.end_of_dataloader), remainder=int(gs.remainder))
    STATE['current'] = None
    loss, generated, labels = original_prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=ignore_keys,
                                                       **gen_kwargs)
    record['generate'] = STATE['current']
    record['returned'] = dict(loss=None if loss is None else float(loss), generated_shape=list(generated.shape),
                              labels_shape=list(labels.shape))
    append(f'rank-{RANK}-steps.jsonl', record)
    STATE['step'] += 1
    return loss, generated, labels


CustomTrainer.prediction_step = observed_prediction_step
original_compute_longform_metrics = train.compute_longform_metrics


def observed_compute_longform_metrics(pred, trainer, output_dir, text_norm, metrics_list=None, dataset=None,
                                      save_visualizations=True):
    if trainer.accelerator.is_main_process:
        tok = trainer.processing_class
        pad = tok.pad_token_id

        def text(row):
            row = row[(row != -100) & (row != pad)]
            return tok.decode(row, skip_special_tokens=True).strip()

        rows = [(text(l), text(p)) for l, p in zip(pred.label_ids, pred.predictions)]
        seen = {}
        for i, (label, _) in enumerate(rows):
            seen.setdefault(label, []).append(i)
        dup = {k: v for k, v in seen.items() if len(v) > 1}
        record = dict(rank=RANK, unix=time.time(), output_dir=output_dir, dataset_length=int(len(dataset)),
                      predictions_shape=list(pred.predictions.shape), label_ids_shape=list(pred.label_ids.shape),
                      gathered_rows=[dict(label=l, hypothesis=p) for l, p in rows], duplicate_labels=dup,
                      duplicates_with_differing_hypotheses=sorted(k for k, v in dup.items() if len({rows[i][1] for i in v}) > 1))
        (RECORDS/f'rank-{RANK}-gathered.json').write_text(json.dumps(record)+'\n')
    result = original_compute_longform_metrics(pred, trainer, output_dir, text_norm, metrics_list=metrics_list,
                                               dataset=dataset, save_visualizations=save_visualizations)
    append(f'rank-{RANK}-events.jsonl', dict(event='compute_longform_metrics returned', unix=time.time(),
                                              metrics={k: float(v) for k, v in result.items()}))
    return result


train.compute_longform_metrics = observed_compute_longform_metrics

if __name__ == '__main__':
    main_py = SRC/'src/main.py'
    sys.argv = [str(main_py)] + sys.argv[1:]
    append(f'rank-{RANK}-events.jsonl', dict(event='start', unix=time.time(), argv=sys.argv, pid=os.getpid(),
                                              env={k: os.environ.get(k) for k in ['RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'MASTER_PORT',
                                                                                   'CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS']},
                                              cuda_available=torch.cuda.is_available(), torch=torch.__version__))
    runpy.run_path(str(main_py), run_name='__main__')
    append(f'rank-{RANK}-events.jsonl', dict(event='finished', unix=time.time(), generate_calls=STATE['generate_calls'],
                                              steps=STATE['step']))
