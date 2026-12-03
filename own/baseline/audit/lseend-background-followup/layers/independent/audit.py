"""Reconstruct native inputs and evaluate two AMI meetings with no labels in inference."""
from collections import defaultdict
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
LAYERS = HERE.parent
ART = (HERE.parents[3]/".artifacts").resolve()
PF = ART/"outputs/lseend-paperfaithful-20261202"
DATA = PF/"A/data-dev"
TREE = PF/"B/tree/LS-EEND"
CFG = TREE/"conf/spk_onl_conformer_retention_enc_dec_nonautoreg_ami_infer.yaml"
CKPT = ART/"models/lseend/ami.ckpt"
SELECT = ("IB4001","IB4002")
STAGES = ["acoustic","projection","projection_norm","block_1","block_2","block_3","block_4",
          "speaker_embedding","speaker_posterior"]
sys.path[:0] = [str(TREE), str(ART/"env/lseend-independent-lightning-overlay")]
import numpy as np
import soundfile as sf


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20), b""):
            h.update(block)
    return h.hexdigest()


def array_hash(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def save(path, data):
    import tempfile
    with tempfile.NamedTemporaryFile("w", dir=HERE, delete=False) as f:
        try:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.link(f.name,path)
        finally:
            os.unlink(f.name)


def limits():
    group = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().split("0::")[1].strip().lstrip("/")
    cpu = list(os.sched_getaffinity(0))
    quota, period = map(int, (group/"cpu.max").read_text().split())
    mem = int((group/"memory.max").read_text())
    assert len(cpu) == 1 and 0 < quota <= period and 0 < mem <= 4*2**30
    assert (group/"memory.swap.max").read_text().strip() == "0" and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    return dict(cpu=cpu, quota=quota/period, memory_cap=mem, memory_peak=int((group/"memory.peak").read_text()),
                cgroup=str(group))


def labels_and_sources():
    prep = read(DATA/"prepare.json")
    for k,v in prep["kaldi_files_sha256"].items():
        assert sha(DATA/k) == v
    roster = (ART/"src/ami/lists/dev.meetings.txt").read_text().split()
    assert len(set(roster)) == len(roster) == 18
    tables = dict(line.split(maxsplit=1) for line in (DATA/"wav.scp").read_text().splitlines())
    durations = dict(line.split() for line in (DATA/"reco2dur").read_text().splitlines())
    utt2spk = dict(line.split() for line in (DATA/"utt2spk").read_text().splitlines())
    times = defaultdict(list)
    for line in (DATA/"segments").read_text().splitlines():
        utt, rec, start, end = line.split()
        times[rec].append((utt2spk[utt], Decimal(start), Decimal(end)))
    raw_data = ART/"data/ami-dev"
    manifest = {r["session"]:r for r in read(raw_data/"manifest.json") if r["channel"] == "ihm"}
    prepared = {r["uid"]:r for r in prep["records"]}
    assert set(roster) == set(tables) == set(times) == set(durations) == set(prepared) == set(manifest)
    out = {}
    for uid in sorted(roster):
        wav = Path(tables[uid])
        source = raw_data/manifest[uid]["file"]
        rttm = ART/f"src/ami/only_words/rttms/dev/{uid}.rttm"
        raw_sha, wav_sha, label_sha = map(sha, (source,wav,rttm))
        meta = prepared[uid]
        assert raw_sha == manifest[uid]["sha256"] == meta["raw_sha256"]
        assert wav_sha == meta["wav_8k_sha256"] and label_sha == meta["reference_rttm_sha256"]
        info = sf.info(str(wav))
        assert (info.samplerate,info.channels,info.frames) == (8000,1,meta["frames_8k"])
        frames = int(int(float(durations[uid])*8000/80)/10)
        assert frames == info.frames // 800
        reference = []
        for line in rttm.read_text().splitlines():
            kind, rid, _, start, duration, _, _, speaker, *_ = line.split()
            assert (kind,rid) == ("SPEAKER",uid)
            reference.append((speaker,Decimal(start),Decimal(start)+Decimal(duration)))
        assert reference == times[uid]
        speakers = sorted({v[0] for v in reference})
        labels = np.zeros((frames,len(speakers)),dtype=bool)
        for speaker,start,end in reference:
            # Native labeler rounds at 10 ms then keeps frames 0,10,..., not rounded 100 ms endpoints.
            lo, hi = [int(np.rint(float(t)*8000/80)) for t in (start,end)]
            labels[max(0,(lo+9)//10):max(0,(hi+9)//10),speakers.index(speaker)] = True
        out[uid] = (labels, dict(speakers=speakers, model_frames=frames, wav_frames=info.frames,
                    wav_path=str(wav), source_audio=str(source), raw_sha256=raw_sha, wav_sha256=wav_sha,
                    rttm_path=str(rttm), rttm_sha256=label_sha, kaldi_matches_rttm=True,
                    labels_sha256=array_hash(labels)))
    return out


def folds(labels, block):
    single = labels.sum(1) == 1
    identity = labels.argmax(1)
    parity = (np.arange(len(labels))//block)%2
    counts = [labels[single & (parity == p)].sum(0).tolist() for p in (1,0)]  # published rows odd, even
    ids = np.flatnonzero(np.min(counts,axis=0)>=10)
    return ids, identity, single, parity, dict(eligible_speaker_indices=ids.tolist(),solo_counts_by_fold=counts)


def probe(values, labels, block):
    ids, y, solo, parity, result = folds(labels,block)
    k = len(ids)
    if k < 2:
        return result
    def scale(x):
        return x / np.maximum(np.sqrt(np.einsum("ij,ij->i",x,x))[:,None],1.e-12)
    confusions = []
    rates, shifts = [], []
    for held in (0,1):
        vectors = [scale(values[solo & (parity != held) & (y==speaker)].astype("float64")) for speaker in ids]
        centroids = scale(np.stack([v.mean(0) for v in vectors]))
        mask = solo & (parity == held) & np.isin(y,ids)
        pred = np.argmax(scale(values[mask].astype("float64")) @ centroids.T,axis=1)
        true = np.searchsorted(ids,y[mask])
        c = np.bincount(k*true+pred,minlength=k*k).reshape(k,k)
        freq = c/c.sum(1,keepdims=True)
        rates.extend(freq.diagonal())
        shifts.extend(freq[np.arange(k),(np.arange(k)+1)%k])
        confusions.append(c.tolist())
    acc = float(np.mean(rates))
    return dict(**result, chance=1/k, balanced_accuracy=acc, adjusted=(k*acc-1)/(k-1),
                shifted_balanced_accuracy=float(np.mean(shifts)), held_even_then_odd_confusion=confusions)


def features(path, frames):
    import librosa
    wave,rate = sf.read(str(path),frames=frames*800,dtype="float64")
    assert rate == 8000 and len(wave) == frames*800
    spectrum = librosa.stft(wave,n_fft=256,win_length=200,hop_length=80).T[:-1]
    mel = librosa.filters.mel(sr=8000,n_fft=256,n_mels=23)
    logmel = np.log10(np.maximum(np.dot(np.abs(spectrum)**2,mel.T),1.e-10))
    centered = (logmel - np.cumsum(logmel,axis=0)/np.arange(1,len(logmel)+1)[:,None]).astype("float32")
    padded = np.pad(centered,((7,7),(0,0)))
    return padded[np.arange(frames)[:,None]*10+np.arange(15)].reshape(frames,345)


def network():
    import torch
    import hyperpyyaml
    from nnet.model.onl_conformer_retention_enc_1dcnn_tfm_retention_enc_linear_non_autoreg_pos_enc_l2norm_emb_loss_mask import OnlineConformerRetentionDADiarization
    tree = read(TREE.parent/"tree.json")
    for name, expected in tree["manifest"].items():
        if name.endswith((".py",".yaml")):
            assert sha(TREE/name) == expected
    with CFG.open() as f:
        cfg = hyperpyyaml.load_hyperpyyaml(f)
    assert cfg["data"]["feat_type"] == "logmel23_cummn" and cfg["data"]["label_delay"] == 0
    model = OnlineConformerRetentionDADiarization(n_speakers=None,in_size=345,**cfg["model"]["params"])
    state = torch.load(CKPT,map_location="cpu")
    assert all(k.startswith("model.") for k in state)
    model.load_state_dict({k[6:].replace("dec.attractor_decoder.layers.","dec.layers."):v for k,v in state.items()},
                          strict=True)
    return model.eval()


def infer(model, audio):
    """Direct composition of release modules. Temporal retention sees the entire recording for each head."""
    import torch
    import torch.nn.functional as F
    results = {"acoustic":audio}
    n = len(audio)
    padding = (-n)%model.recurrent_chunk_size
    def remember(name,tensor):
        results[name] = tensor[0,:n].numpy().copy()
    with torch.no_grad():
        encoder = model.enc.encoder
        h = F.pad(torch.from_numpy(audio)[None],(0,0,0,padding))
        h = encoder.input_projection(h)
        remember("projection",h)
        h = encoder.layer_norm(h)
        remember("projection_norm",h)
        for i,block in enumerate(encoder.layers,1):
            h = block(h)
            remember(f"block_{i}",h)
        h = F.pad(h[:,:n],(0,0,0,padding))
        h = F.normalize(model.cnn(h.transpose(1,2)).transpose(1,2),dim=-1)
        remember("speaker_embedding",h)
        heads = 7  # fixed silence, five speaker slots, termination
        pos = model.dec.pos_enc.pe[:,:heads]
        # Position conversion and speaker attention are independent across time.
        a = torch.empty((h.shape[1], heads, h.shape[-1]))
        for j in range(0,len(a),500):
            v = h[0,j:j+500]
            a[j:j+500] = model.dec.convert(torch.cat([v[:,None].expand(-1,heads,-1),
                                                     pos.expand(len(v),-1,-1)],dim=-1))
        for layer in model.dec.layers:
            assert not layer.norm_first
            for head in range(heads):
                v = a[:,head].contiguous()[None]
                a[:,head] = layer.norm11(v + layer._sa_block1(v,None,None))[0]
            for j in range(0,len(a),500):
                v = a[j:j+500]
                v = layer.norm21(v + layer._sa_block2(v,None,None))
                a[j:j+500] = layer.norm22(v + layer._ff_block(v))
        logits = torch.matmul(h[0,:n,None,:],F.normalize(a[:n],dim=-1).transpose(-1,-2)).squeeze(1)[:,1:-1]
        results["speaker_posterior"] = logits.sigmoid().numpy()
    return results, logits.numpy()


def main():
    import h5py
    import torch
    import librosa
    limits()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert sha(CKPT) == "5b1df8f050faabda0432a650567c0e4db9826e54ba7d709677bfe3e62db5a73e"
    prefix = read(LAYERS/"result.json")
    sources = labels_and_sources()
    prefixes = {}
    for uid,(labels,source) in sources.items():
        record = prefix["recordings"][uid]
        assert array_hash(labels[:3000]) == record["labels_sha256"]
        views = {}
        for name,n,b in (("30s",300,30),("300s",3000,300)):
            fb = folds(labels[:n],b)[-1]
            reference = record["views"][name]
            for stage in [reference["label_control"],*reference["stages"].values()]:
                assert all(stage[key] == v for key,v in fb.items())
                assert ("adjusted" in stage) == (len(fb["eligible_speaker_indices"])>=2)
            views[name] = fb
        prefixes[uid] = dict(**source,views=views)
    save(HERE/"prefix.json",dict(records=prefixes,kaldi_files=read(DATA/"prepare.json")["kaldi_files_sha256"],
            prepare_sha256=sha(DATA/"prepare.json"), registration_sha256=sha(LAYERS/"PROTOCOL.md"),
            prefix_result_sha256=sha(LAYERS/"result.json")))
    model = network()
    for uid in SELECT:
        source = sources[uid][1]
        print(uid,"input construction",flush=True)
        audio = features(Path(source["wav_path"]),source["model_frames"])
        official = read(LAYERS/f"whole/{uid}.json")
        feat_hash = array_hash(audio)
        assert feat_hash == official["features_sha256"] and array_hash(audio[:3000]) == prefix["recordings"][uid]["features_sha256"], feat_hash
        print(uid,"full CPU forward",audio.shape,flush=True)
        values,logits = infer(model,audio)
        labs = sources[uid][0]
        assert array_hash(labs) == official["labels_sha256"]
        saved_results = {}
        for side in "AB":
            folder = PF/side/"run-dev-S5"
            pred, = folder.glob(f"outputs/**/preds/{uid}.npy")
            stored = np.load(pred,allow_pickle=False)
            h5 = folder/f"h5/{uid}.h5"
            with h5py.File(h5) as f:
                saved_h5 = f["T_hat"][:]
            probs = values["speaker_posterior"]
            assert logits.shape == stored.shape == saved_h5.shape == (len(labs),5)
            diff = int(np.count_nonzero((logits>0) != (stored>0)))
            h5_diff = int(np.count_nonzero((logits>0) != (saved_h5>0.5)))
            saved_results[side] = dict(path=str(pred),sha256=sha(pred),decisions=stored.size,disagreements=diff,
                agreement=1-diff/stored.size,max_abs_logit_difference=float(np.max(np.abs(logits-stored))),
                h5_path=str(h5),h5_sha256=sha(h5),h5_disagreements=h5_diff,
                max_abs_h5_posterior_difference=float(np.max(np.abs(probs-saved_h5))))
        label_control = probe(np.eye(labs.shape[1])[labs.argmax(1)],labs,300)
        scores = {k:probe(v,labs,300) for k,v in values.items()}
        errors = {}
        for k,score in {"label_control":label_control,**scores}.items():
            want = official["views"]["whole"]
            ref = want["label_control"] if k == "label_control" else want["stages"][k]
            assert all(score[field]==ref[field] for field in ("eligible_speaker_indices","solo_counts_by_fold"))
            errors[k] = {f:abs(score[f]-ref[f]) for f in ("adjusted","balanced_accuracy","shifted_balanced_accuracy")}
        save(HERE/f"{uid}.json",dict(frames=len(labs),dimensions={k:list(v.shape) for k,v in values.items()},
            features_sha256=feat_hash,labels_sha256=array_hash(labs),logits_sha256=array_hash(logits),
            representations_sha256={k:array_hash(v) for k,v in values.items()},scores=scores,label_control=label_control,
            absolute_probe_differences=errors,saved_hypotheses=saved_results,versions=dict(python=sys.version,
            executable=sys.executable,torch=torch.__version__,librosa=librosa.__version__,numpy=np.__version__),
            upstream_tree_manifest=sha(TREE.parent/"tree.json"),checkpoint_sha256=sha(CKPT),config_sha256=sha(CFG),
            script_sha256=sha(Path(__file__)),limits=limits()))
        print(uid,"complete",saved_results["A"]["disagreements"],flush=True)
        del values, audio, logits
    print("finished",flush=True)


if __name__ == "__main__":
    main()
