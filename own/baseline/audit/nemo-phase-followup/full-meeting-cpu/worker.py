"""Fresh CPU worker for one TS3003c arm. Launched by manage.py."""
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]
ART = BASE / ".artifacts"
ORIGINAL = ART / "outputs/nemo-official-cu13-sdm-0.32"
MANIFEST = ORIGINAL / "audio.jsonl"
MODEL = ART / "models/nemotron/Nemotron-3-Diarization.nemo"
COHORT = BASE / "evidence/inputs/nemotron-full-batch-features-nemo-official-cu13-sdm-30.4-cu12.json"
UID = "TS3003c"
STATE_FIELDS = ("spkcache", "spkcache_lengths", "spkcache_preds", "spkcache_compressed",
                "fifo", "fifo_lengths", "fifo_preds", "spk_perm", "mean_sil_emb", "n_sil_frames")
CONFIG = dict(chunk_len=3, chunk_left_context=0, chunk_right_context=1, fifo_len=264,
              spkcache_len=264, spkcache_update_period=222)
CG = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[-1].lstrip("/")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def tensor(x):
    buf = x.detach().contiguous().reshape(-1).view(torch.uint8).numpy()
    return [list(x.shape), str(x.dtype), hashlib.sha256(memoryview(buf)).hexdigest()]


def segment(model, row, probe):
    import soundfile as sf
    from lhotse import CutSet
    from omegaconf import OmegaConf
    from nemo.collections.asr.parts.utils.transcribe_utils import read_and_maybe_sort_manifest

    wav = row["audio_filepath"]
    info = sf.info(wav)
    assert (info.frames, info.channels, info.samplerate) == (41120000, 1, 16000)
    if probe:
        samples, _ = sf.read(wav, frames=38400, dtype="float32")
        return torch.from_numpy(samples).unsqueeze(0), torch.tensor([len(samples)])
    ordered = read_and_maybe_sort_manifest(str(MANIFEST), try_sort=True)
    ids = [Path(r["audio_filepath"]).stem for r in ordered]
    hist = json.loads(COHORT.read_bytes())["managed"]["result"]["batches"][0]
    assert ids == hist["recording_ids"] and ids[2] == UID and hist["sub_batches_card"][0] == [0,12]
    assert hist["sample_lengths"][2] == info.frames
    sorted_file = Path.cwd() / "sorted.jsonl"
    sorted_file.write_text("".join(json.dumps(r)+"\n" for r in ordered))
    cfg = OmegaConf.create(OmegaConf.to_container(model._cfg.test_ds, resolve=True))
    OmegaConf.set_struct(cfg, False)
    cfg.update(dict(manifest_filepath=str(sorted_file), use_lhotse=True, use_bucketing=False,
                    batch_duration=100000, batch_size=32, num_spks=-1, drop_last=False,
                    num_workers=0, pin_memory=False, session_len_sec=-1))
    model.setup_test_data(test_data_config=cfg)
    cuts = list(next(iter(model._test_dl.sampler)))
    assert [Path(c.recording.sources[0].source).stem for c in cuts] == ids
    audio, lengths, *_ = model._test_dl.dataset[CutSet.from_cuts([cuts[2]])]
    assert lengths.tolist() == [info.frames] and list(audio.shape) == [1, info.frames]
    raw = hashlib.sha256()
    for block in sf.blocks(wav, blocksize=262144, dtype="float32"):
        raw.update(memoryview(block).cast("B"))
    assert tensor(audio)[-1] == raw.hexdigest()
    return audio, lengths


def score(out, row, pred, factor, probe):
    from nemo.collections.asr.metrics.der import _count_speakers_in_manifest_region, score_labels
    from nemo.collections.asr.parts.utils.diarization_utils import convert_pred_mat_to_segments
    from nemo.collections.asr.parts.utils.speaker_utils import (
        audio_rttm_map, get_uem_object, labels_to_supervisions, rttm_to_labels)
    from nemo.collections.asr.parts.utils.vad_utils import load_postprocessing_from_yaml

    folder = Path.cwd() if probe else out
    if probe:
        line = json.dumps(dict(row, duration=2.4))
    else:
        line, = [s for s in MANIFEST.read_text().splitlines() if json.loads(s) == row]
    (folder/"audio.jsonl").write_text(line+"\n")
    mapping = audio_rttm_map(str(folder/"audio.jsonl"))
    target = folder/"rttm"
    target.mkdir()
    convert_pred_mat_to_segments(mapping, load_postprocessing_from_yaml(None), [pred],
                                 unit_10ms_frame_count=factor, bypass_postprocessing=True, out_rttm_dir=str(target))
    rttm = target / (UID+".rttm")
    if probe:
        return dict(converter_completed=True, output_exists=rttm.exists())
    end = row["duration"]
    ref = labels_to_supervisions(rttm_to_labels(row["rttm_filepath"]), UID)
    hyp = labels_to_supervisions(rttm_to_labels(str(rttm)), UID, audio_end=end)
    uem = get_uem_object([[0,end]], UID)
    _, _, (der, conf, fa, miss) = score_labels(mapping, [[UID,ref]], [[UID,hyp]], [uem],
                                               collar=0.0, ignore_overlap=False)
    nr, nh = [_count_speakers_in_manifest_region(v,row) for v in (ref,hyp)]
    return dict(DER_percent=der*100, confusion_percent=conf*100, false_alarm_percent=fa*100,
                miss_percent=miss*100, reference_speakers=nr, predicted_speakers=nh,
                SCA_percent=100*int(nr==nh), turns=len(rttm.read_text().splitlines()), rttm_sha256=sha(rttm))


def main(out, arm, precision, probe):
    import numpy as np
    from lightning.pytorch import seed_everything
    from nemo.collections.asr.models import SortformerEncLabelModel
    import nemotron_lean_frontend as lean

    assert not torch.cuda.is_available() and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert int((CG/"memory.max").read_text()) <= 6*2**30 and len(os.sched_getaffinity(0)) <= 2
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    seed_everything(42)
    row, = [r for r in map(json.loads,MANIFEST.read_text().splitlines()) if Path(r["audio_filepath"]).stem==UID]
    assert row["duration"]==2570 and row["offset"]==0
    files = {k:sha(p) for k,p in dict(manifest=MANIFEST, wav=row["audio_filepath"], ref=row["rttm_filepath"],
                 model=MODEL, lean=lean.__file__, cohort=COHORT, command=ORIGINAL/"command.json",
                 worker=Path(__file__), preregistration=HERE/"preregister.md").items()}
    assert files["manifest"]=="e0ddd2733e8f630de73f37846b3d5c02399231acf8a37ca4f441d4df0c5ae484"
    assert files["wav"]=="b2957066c100051d7835ac50231ec55ad5f35fafb2e2a9340670a0acaefb4173"
    assert files["ref"]=="bebc0ab9335677bb4af468bf41274c041747eac1f6a38816a6fefe9e5cb2cf85"
    assert files["model"]=="867c53f552998f772e5b5e5c082962ae85ee7ca5669c2bc17d7f615133d4e96d"
    assert files["lean"]=="9483387f36d7bc1b901faa83d47cd003483841dec1c68e51082c9d36732c4fa0"
    dtype = torch.bfloat16 if precision=="bf16" else torch.float32
    model = SortformerEncLabelModel.restore_from(str(MODEL.resolve()), map_location=torch.device("cpu")).to(dtype).eval()
    model.max_batch_dur = 3000.0
    model.async_streaming = model.async_pad_to_max = model.sortformer_modules.async_desync_updates = False
    for k,v in CONFIG.items():
        setattr(model.sortformer_modules,k,v)
    model._check_streaming_parameters()
    assert model.streaming_mode and model.output_subsampling_factor==1 and model.encoder.subsampling_factor==8
    assert not model.preprocessor.featurizer.training
    audio,lengths = segment(model,row,probe)
    lean.use_featurizer(model.preprocessor.featurizer, lean=arm=="lean")
    if arm=="lean":
        model.process_signal = lean.lean_process_signal.__get__(model)
    record = dict(arm=arm, precision=precision, probe=probe, torch=torch.__version__, seed=42, sha256=files,
                  row=row, cohort_row_zero_based=2, cohort_size=12, input=tensor(audio), sample_lengths=lengths.tolist(),
                  settings=CONFIG, async_streaming=False, output_subsampling_factor=model.output_subsampling_factor,
                  computation_threads=torch.get_num_threads(), cpus=sorted(os.sched_getaffinity(0)),
                  memory_max=int((CG/"memory.max").read_text()), configured_dither=model.preprocessor.featurizer.dither)
    def frontend(_module,_args,ret):
        features, lens = ret
        record["features"]=tensor(features)
        record["feature_lengths"]=lens.tolist()
        record["expected_steps"]=math.ceil(lens.item()/24)
    model.preprocessor.register_forward_hook(frontend)
    step_fn, encoder_fn = model.forward_streaming_step, model.frontend_encoder
    current = {}
    def encoder(*args,**kwargs):
        x,n = encoder_fn(*args,**kwargs)
        current["encoder"]=[tensor(x),n.tolist()]
        return x,n
    model.frontend_encoder=encoder
    steps=0
    started=time.monotonic()
    with gzip.open(out/"steps.jsonl.gz","wt",compresslevel=1) as trace:
        def step(**kwargs):
            nonlocal steps
            current.clear()
            previous=kwargs["total_preds"].shape[1]
            current["chunk"]=[tensor(kwargs["processed_signal"]), kwargs["processed_signal_length"].tolist(),
                              int(kwargs["left_offset"]), int(kwargs["right_offset"])]
            state,total=step_fn(**kwargs)
            assert "encoder" in current
            assert set(vars(state)).issubset(STATE_FIELDS), vars(state).keys()
            current["cache"]={k:tensor(v) if torch.is_tensor(v) else v
                              for k in STATE_FIELDS if (v:=getattr(state,k)) is not None}
            current["posterior"]=[previous,total.shape[1],tensor(total[:,previous:])]
            trace.write(json.dumps(dict(step=steps,**current),separators=(",",":"))+"\n")
            steps+=1
            if steps==1 or steps%64==0:
                trace.flush()
                write(out/"progress.json",dict(completed=steps,expected=record["expected_steps"],
                      emitted_frames=total.shape[1],seconds=time.monotonic()-started,
                      rss_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
            return state,total
        model.forward_streaming_step=step
        try:
            with torch.inference_mode(),torch.autocast("cpu",dtype=torch.bfloat16,enabled=precision=="bf16"):
                pred=model.forward(audio_signal=audio,audio_signal_length=lengths)
        except RuntimeError as exc:
            if not (probe and precision=="bf16" and "dtype" in str(exc).lower()):
                raise
            record.update(outcome="bf16_dtype_failure",steps=steps,error=str(exc),traceback=traceback.format_exc())
            write(out/"result.json",record)
            return
    elapsed=time.monotonic()-started
    assert steps==record["expected_steps"] and steps>=2
    n=record["feature_lengths"][0]
    assert abs(n-audio.shape[1]/160)<=1 and list(pred.shape)==[1,n,8] and torch.isfinite(pred).all()
    counters={k:lean.SPY[k] for k in ("featurizer_forward_official","featurizer_forward_lean","lean_stft","lean_power_sum")}
    assert list(counters.values())==([1,0,0,0] if arm=="official" else [0,1,1,1])
    if not probe:
        np.save(out/"posterior.npy",pred.detach().float().numpy(),allow_pickle=False)
    record.update(outcome="complete",steps=steps,posterior=tensor(pred),frontend_calls=counters,
                  infer_seconds=elapsed,rtf=elapsed/(audio.shape[1]/16000),score=score(out,row,pred,1,probe),
                  rss_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                  cgroup_peak_bytes=int((CG/"memory.peak").read_text()),cuda_initialized=torch.cuda.is_initialized())
    assert not record["cuda_initialized"]
    write(out/"result.json",record)


if __name__=="__main__":
    out,arm,precision,mode=sys.argv[1:]
    sys.path.insert(0,str(BASE/"tools"))
    import torch
    main(Path(out),arm,precision,mode=="preflight")
