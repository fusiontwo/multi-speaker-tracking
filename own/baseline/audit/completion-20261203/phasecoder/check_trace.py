"""Re-score saved layer data and replay azimuth label sampling independently."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import soundfile

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/"phasecoder-geometry-followup"))
import continuous_axes as src
R=src.R


def main():
    record=src.read(HERE/"trace.json")
    arrays=np.load(HERE/"tensors.npz")
    dry,_,_,circles,arbitrary,*_=src.fixtures()
    phy=[]
    for i,m in enumerate((circles[0],arbitrary[0])):
        for k in range(16):
            ix=i*16+k
            az=arrays["truth"][ix]
            angle=np.radians(az)
            point=2*np.array([np.cos(angle),np.sin(angle),0])
            pred,_,_=src.observe(arrays["wave"][ix],m,point,az)
            phy.append(float(pred))
    obs_hits=int((src.angle_error(phy,arrays["truth"])<=10).sum())
    assert obs_hits==len(phy)
    check={}
    for name in ("initial","endpoint","release6m"):
        logits=arrays[name+"_logits"]
        rederived=logits[:,:37].argmax(1)*10-180
        np.testing.assert_array_equal(rederived,arrays[name+"_angle"].ravel())
        post=np.exp(logits-logits.max(1,keepdims=True))
        np.testing.assert_allclose(post/post.sum(1,keepdims=True),arrays[name+"_posterior"],atol=3e-7)
        check[name]=dict(ever_active=np.any(arrays[name+"_relu1"]>0,axis=0).sum().item(),
                         forced_classes=len(np.unique(rederived)),all_classes=len(np.unique(logits.argmax(1))))
    assert check["endpoint"]["forced_classes"]==1 and np.all(arrays["endpoint_angle"]==50)
    assert check["endpoint"]["ever_active"]==2
    assert np.max(np.ptp(arrays["endpoint_logits"],axis=0))>0
    assert not np.all(arrays["initial_angle"]==50)
    assert record["models"]["endpoint"]["bias_winner"]!=23
    eq=src.read(src.PARENT/"cpu-equivalence.json")
    lengths=[soundfile.info(str(p)).frames for p in R.train_pool_files(9,900)[:600]]
    rng=np.random.default_rng(1000)
    counts=np.zeros(38,dtype=np.int64)
    first4=[]
    grid=R.grids()
    for i in range(48000):
        az=rng.uniform(-180,180,128)
        dist=rng.uniform(1,3,128)
        # Both bounded integer calls consume the same random bits as the source generator.
        for _ in range(128):
            utterance=int(rng.integers(len(lengths)))
            rng.integers(0,lengths[utterance]-R.FRAME+1)
        ii=np.abs(az[:,None]-grid[0][None]).argmin(1)
        counts+=np.bincount(ii,minlength=38)
        if i<4:
            labels=np.stack([ii,np.full(128,8),np.abs(grid[2][None]-dist[:,None]).argmin(1)],1).astype("i4")
            current=hashlib.sha256(labels.tobytes()).hexdigest()
            assert current==eq["train_batches"][i]["continuous"][3]
            first4.append(current)
    pred=np.load(src.PARENT/"predictions.npz")
    val=np.bincount(pred["labels"][:,0],minlength=38)
    assert counts.sum()==6144000 and val.sum()==512
    result=dict(observer_hits=obs_hits,n=len(phy),observer_azimuths=phy,models=check,
                train_label_counts=counts.tolist(),val_label_counts=val.tolist(),first4_label_sha256=first4,
                train_modal_class=int(counts.argmax()),validation_modal_class=int(val.argmax()),
                history_kind="Only final weights saved for this continuous run; 1,000-step summaries contain aggregate scores.",
                tensors_sha256=hashlib.sha256((HERE/"tensors.npz").read_bytes()).hexdigest())
    (HERE/"independent.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
