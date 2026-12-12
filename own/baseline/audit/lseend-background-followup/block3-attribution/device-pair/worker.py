"""One CPU reference materialization or one admitted CUDA measurement using the same executable."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import common as c
import fcntl
import hashlib
import os
from collections import defaultdict


def authorize(device):
    if device=="cpu":
        assert os.environ["CUDA_VISIBLE_DEVICES"]==""
        return
    assert device=="cuda" and os.environ["CUDA_VISIBLE_DEVICES"]=="0"
    claim=c.read(c.HERE/"claim.json")
    assert claim["queue_pid"]==os.getppid() and claim["invocation"]==os.environ["INVOCATION_ID"]
    fds=list(map(int,os.environ["LSEEND_LEASES"].split(",")))
    assert len(fds)==2
    for name,fd in zip(c.LOCKS,fds):
        assert os.path.samestat(os.fstat(fd),(c.ART/name).stat())
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)


def measure(device):
    authorize(device)
    import numpy as np
    import torch
    import yaml
    path_backup=sys.path.copy()
    sys.path.insert(0,str(c.HERE.parent.parent/"layers/independent"))
    from audit import probe
    sys.path[:]=[str(c.TREE),*path_backup]
    from nnet.model.onl_conformer_retention_enc_1dcnn_tfm_retention_enc_linear_non_autoreg_pos_enc_l2norm_emb_loss_mask import OnlineConformerRetentionDADiarization
    assert Path(sys.prefix).resolve()==c.PAIR_PY.parent.parent and torch.__version__=="2.8.0+cu128"
    torch.set_num_interop_threads(1)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    cpu=device=="cpu"
    primary=c.cpu_source()
    inp=c.read(c.HERE/"inputs.json")
    assert inp["official_cpu_receipt_sha256"]==c.sha(c.A)
    cpu_file=c.HERE/"cpu-reference.json"
    reference=None if cpu else c.read(cpu_file)
    runtime=dict(executable=sys.executable,python=sys.version,torch=torch.__version__,cuda_build=torch.version.cuda,
                 torch_module=torch.__file__,torch_C_sha256=c.sha(Path(torch._C.__file__)),numpy=np.__version__,
                 matmul_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_tf32=torch.backends.cudnn.allow_tf32)
    if not cpu:
        assert reference["runtime"]==runtime and reference["worker_sha256"]==c.sha(Path(__file__))
        torch.cuda.set_per_process_memory_fraction(.27,0)
    cfg=yaml.safe_load((c.REG/"evaluation.yaml").read_text())
    model=OnlineConformerRetentionDADiarization(n_speakers=cfg["data"]["num_speakers"],in_size=345,**cfg["model"]["params"])
    with torch.serialization.safe_globals([defaultdict,float]):
        ckpt=torch.load(c.CKPT,map_location="cpu",weights_only=True)
    assert all(k.startswith("model.") for k in ckpt)
    model.load_state_dict({k[6:].replace("dec.attractor_decoder.layers.","dec.layers."):v for k,v in ckpt.items()},strict=True)
    del ckpt
    model=model.eval().to(device)
    def raw(x):
        return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
    def diff(x,y):
        assert x.shape==y.shape and np.isfinite(x).all() and np.isfinite(y).all()
        d=x.astype("float64")-y
        return dict(max_abs=float(np.max(np.abs(d))),rms=float(np.sqrt(np.mean(d*d))),exact=bool(np.array_equal(x,y)))
    results={}
    with torch.no_grad():
        for uid in c.MEETINGS:
            src=primary["records"][uid]
            arr={}
            for key,proof in inp["records"][uid].items():
                p=c.arraypath(uid,key)
                assert c.sha(p)==proof["npy_sha256"]
                arr[key]=np.load(p,allow_pickle=False)
                assert raw(arr[key])==proof["raw_sha256"]
            h=torch.from_numpy(arr["block2"]).to(device)
            lab=arr["labels"]
            n=len(lab)
            row={}
            for name,layer in zip(c.STAGES,model.enc.encoder.layers[2].sequential,strict=True):
                h=layer(h)
                obs=h[0,:n].cpu().numpy().copy()
                score=probe(obs,lab,300)
                historical=src["block3"]["sublayers"][name]
                metrics=dict(raw_sha256=raw(obs),shape=list(obs.shape),adjusted=score["adjusted"],
                             balanced_accuracy=score["balanced_accuracy"],confusions=score["held_even_then_odd_confusion"])
                assert np.isfinite(obs).all()
                metrics["prior_cpu_adjusted"]=historical["score"]["adjusted"]
                metrics["prior_cpu_tensor_hash_equal"]=historical["sha256"]==metrics["raw_sha256"]
                target=c.arraypath(uid,"cpu-"+name)
                if cpu:
                    with target.open("xb") as f: np.save(f,obs,allow_pickle=False)
                    metrics["npy_sha256"]=c.sha(target)
                else:
                    expected=reference["records"][uid][name]
                    assert c.sha(target)==expected["npy_sha256"]
                    ref=np.load(target,mmap_mode="r")
                    metrics["device_difference"]=dict(**diff(obs,ref),adjusted_difference=score["adjusted"]-expected["adjusted"],
                                                     confusions_equal=metrics["confusions"]==expected["confusions"])
                row[name]=metrics
            x=torch.from_numpy(arr["window"]).to(device)
            logits=model.test([x],[len(x)],7)[0][0][:,1:-1].cpu().numpy().copy()
            saved=Path(src["decoder"]["archived_path"])
            assert c.sha(saved)==src["decoder"]["archived_sha256"]
            arch=np.load(saved,mmap_mode="r")[:980]
            out=dict(raw_sha256=raw(logits),shape=list(logits.shape),prior_cpu_short_hash_equal=raw(logits)==src["decoder"]["direct_sha256"],
                     archived_interior=diff(logits[:980],arch),archived_interior_changes=int(np.sum((logits[:980]>0)!=(arch>0))))
            p=c.arraypath(uid,"cpu-decoder")
            if cpu:
                with p.open("xb") as f: np.save(f,logits,allow_pickle=False)
                out["npy_sha256"]=c.sha(p)
            else:
                assert c.sha(p)==reference["records"][uid]["decoder"]["npy_sha256"]
                ref=np.load(p,allow_pickle=False)
                out["device_difference"]=dict(**diff(logits,ref),decisions=int(logits.size),
                                             changed=int(np.sum((logits>0)!=(ref>0))),
                                             off_to_on=int(np.sum((ref<=0)&(logits>0))),on_to_off=int(np.sum((ref>0)&(logits<=0))))
                with (c.HERE/f"{uid}.gpu-logits.npy").open("xb") as f: np.save(f,logits,allow_pickle=False)
                out["npy_sha256"]=c.sha(c.HERE/f"{uid}.gpu-logits.npy")
            row["decoder"]=out
            results[uid]=row
    report=dict(utc=c.now(),device=device,runtime=runtime,checkpoint_sha256=c.sha(c.CKPT),inputs_sha256=c.sha(c.HERE/"inputs.json"),
                cpu_source_sha256=c.sha(c.A),worker_sha256=c.sha(Path(__file__)),records=results)
    if not cpu:
        report.update(cpu_reference_sha256=c.sha(cpu_file),device_name=torch.cuda.get_device_name(0),
                      capability=torch.cuda.get_device_capability(0),peak_cuda_bytes=torch.cuda.max_memory_allocated(0))
    c.publish(cpu_file if cpu else c.HERE/"result.json",report)


if __name__=="__main__":
    if sys.argv[1:] not in (["cpu"],["cuda"]):
        raise SystemExit("Expected cpu or cuda")
    measure(sys.argv[1])
