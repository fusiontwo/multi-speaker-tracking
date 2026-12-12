"""Observe one row throughout its native outer batch without resetting the stream."""
import gzip
import hashlib
import json
import math
import os
import runpy
from pathlib import Path
import sys

import soundfile as sf
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'full-meeting-cpu'))
from worker import STATE_FIELDS


def tensor(x):
    # Copy to the host before making a contiguous view, avoiding additional GPU allocations.
    host = x.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
    return [list(x.shape), str(x.dtype), hashlib.sha256(memoryview(host)).hexdigest()]


def attach(model, rows, uid, stream, record):
    from nemo.collections.asr.models import SortformerEncLabelModel

    index = next(i for i,r in enumerate(rows) if Path(r['audio_filepath']).stem == uid)
    pos = 0
    active = None
    current = {}
    process = model.process_signal
    encoder = model.frontend_encoder
    step = model.forward_streaming_step
    assert model.test_batch.__func__ is SortformerEncLabelModel.test_batch
    record['test_batch_impl'] = model.test_batch.__module__
    record['process_impl'] = process.__module__

    def features(audio_signal, audio_signal_length):
        nonlocal active, pos
        sizes = audio_signal_length.cpu().tolist()
        batch = rows[pos:pos+len(sizes)]
        # Lhotse rounds source duration to its sample grid.
        assert sizes == [round(r['duration']*16000) for r in batch]
        active = index-pos if pos <= index < pos+len(sizes) else None
        if active is not None:
            r = batch[active]
            with sf.SoundFile(r['audio_filepath']) as wave:
                assert wave.samplerate == 16000 and wave.channels == 1
                wave.seek(round(r['offset']*16000))
                h = hashlib.sha256()
                for block in wave.blocks(blocksize=262144, frames=sizes[active], dtype='float32'):
                    h.update(memoryview(block).cast('B'))
            pcm = tensor(audio_signal[active,:sizes[active]])
            assert pcm[-1] == h.hexdigest(), uid
            record.update(batch_start=pos, row_index=active, sample_lengths=sizes, pcm=pcm)
        pos += len(batch)
        record['rows_seen'] = pos
        f,n = process(audio_signal=audio_signal, audio_signal_length=audio_signal_length)
        if active is not None:
            record.update(features=tensor(f[active]), feature_lengths=n.cpu().tolist(),
                          expected_steps=math.ceil(n.max().item()/(model.sortformer_modules.chunk_len *
                                                                   model.sortformer_modules.subsampling_factor)))
        return f,n

    def observe_encoder(*args, **kwargs):
        x,n = encoder(*args,**kwargs)
        if active is not None:
            assert 'encoder' not in current
            current['encoder'] = [tensor(x[active]), int(n[active])]
        return x,n

    def observe_step(**kw):
        current.clear()
        if active is None:
            return step(**kw)
        prev = kw['total_preds'].shape[1]
        assert prev == record['end']
        current['chunk'] = [tensor(kw['processed_signal'][active]), int(kw['processed_signal_length'][active]),
                            int(kw['left_offset']), int(kw['right_offset'])]
        state, total = step(**kw)
        assert 'encoder' in current and set(vars(state)).issubset(STATE_FIELDS)
        current['cache'] = {key:tensor(v[active]) if torch.is_tensor(v) else v
                            for key in STATE_FIELDS if (v:=getattr(state,key)) is not None}
        end = total.shape[1]
        assert end > prev
        current['posterior'] = [prev,end,tensor(total[active,prev:end])]
        stream.write(json.dumps(dict(step=record['steps'], **current),separators=(',',':'))+'\n')
        record.update(steps=record['steps']+1,end=end)
        return state,total

    model.process_signal = features
    model.frontend_encoder = observe_encoder
    model.forward_streaming_step = observe_step


def main():
    from nemo.collections.asr.parts.utils.transcribe_utils import read_and_maybe_sort_manifest

    mode,uid,script,manifest,*overrides = sys.argv[1:]
    assert mode in ('official','patch') and not Path('predictions.pt').exists()
    smoke = os.environ.get('TRACE_CPU_SMOKE') == '1'
    assert (torch.cuda.is_available() and torch.cuda.device_count()==1) if not smoke else not torch.cuda.is_available()
    sys.path.insert(0,str(Path(script).parent))
    from nemo.collections.asr.models import SortformerEncLabelModel
    if mode=='patch':
        sys.path.insert(0,str(HERE.parents[2]/'tools'))
        import nemotron_lean_frontend as lean
        lean.install()
    rows = read_and_maybe_sort_manifest(manifest, try_sort=True)
    record = dict(mode=mode, uid=uid, torch=torch.__version__, steps=0, end=0, cpu_smoke=smoke)
    restore = SortformerEncLabelModel.restore_from
    with gzip.open('steps.jsonl.gz','xt',compresslevel=1) as stream:
        def load(*args, **kwargs):
            model = restore(*args, **kwargs)
            attach(model,rows,uid,stream,record)
            return model
        SortformerEncLabelModel.restore_from = staticmethod(load)
        sys.argv = [script, *overrides]
        runpy.run_path(script,run_name='__main__')
    assert record['expected_steps']==record['steps']>1 and record['rows_seen']==len(rows)
    assert 0<=record['end']-max(record['feature_lengths'])<8*max(1, int(next(
        v.split('=')[1] for v in overrides if v.startswith('chunk_len='))))
    if mode=='patch':
        spy=lean.report()
        assert spy['patched_code_ran'] and spy['test_batch']==1
        record['lean_calls']={k:spy[k] for k in ('test_batch','lean_stft','featurizer_forward_official','featurizer_forward_lean')}
    else:
        assert record['test_batch_impl']==record['process_impl']=='nemo.collections.asr.models.sortformer_diar_models'
    assert Path('predictions.pt').is_file()
    Path('trace.json').write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':
    main()
