"""Test fixed trained endpoints on strictly new speakers and geometries."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import alignment as align
import minimal as m
from minimal import R, src, np, jnp, jax, nnx


def main():
    assert jax.default_backend()=="cpu"
    dest = HERE/"unseen"
    dest.mkdir(exist_ok=True)
    exclude = {Path(r[0]).parts[1] for r in src.read(HERE/"paired-batches/roster.json")}
    files = [p for p in sorted((R.LIBRI/"test-clean").rglob("*.flac")) if p.parent.parent.name not in exclude]
    dry, roster = m.speech(files,12)
    m.save(dest/"roster.json",roster)
    hp, graph, initial, rest, ut = R.build(R.SMALL,seed=0)
    render = src.renderer()
    path = HERE/"relative-series/4-tile-relative.npz"
    receipt = src.read(path.with_suffix(".json"))
    assert R.tb.sha256(path)==receipt["checkpoint_sha"] and receipt["passed"]
    old = src.PARENT/"final-params.npz"
    assert R.tb.sha256(old)==src.read(src.PARENT/"verified.json")["checkpoint_sha256"]
    models = [(nnx.merge(graph,R.tree_load(old,initial),rest),"repeat",False,"continuous"),
              (nnx.merge(graph,R.tree_load(path,initial),rest),"tile",True,"relative")]
    loader,cfg,_,_=R.import_official()
    large=loader.load_model(checkpoint_path=R.tb.CKPT,hparams=cfg.HParams())
    arrays=[("circle",m.rings([35,120,210,320])),("arbitrary",src.gate._gate3d_microphones(np.random.default_rng(829461),4,4))]
    rot=np.array([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]])
    for label,geometry in arrays:
        data=m.corpus(dry,geometry,m.EIGHT,render,hp,ut)
        R.MIC_LAYOUT="repeat"
        result={"control":m.controls(data,large,hp)}
        wave=data["w"]
        perm=np.roll(np.arange(4),1)
        wf=wave[:,:,perm]
        pf=np.concatenate([np.asarray(ut.get_mag_phase_features(wf[i:i+8],hparams=hp)) for i in range(0,len(wf),8)])
        rotated=data["xyz"] @ rot
        sources=data["source"] @ rot
        np.testing.assert_allclose(np.linalg.norm(data["xyz"]-data["source"][:,None],axis=2),
                                   np.linalg.norm(rotated-sources[:,None],axis=2),atol=1e-6)
        truth=(data["truth"]+90+180)%360-180
        assert max(src.angle_error(truth,np.rad2deg(np.arctan2(sources[:,1],sources[:,0]))))<1e-6
        for model,layout,relative,arm in models:
            R.MIC_LAYOUT=layout
            @jax.jit
            def predict(f,geo):
                return R.forward_logits(model,align.feature(f,relative),geo)[0]
            def evaluate(features,coords,dataset):
                z=np.concatenate([np.asarray(predict(features[i:i+8],coords[i:i+8])) for i in range(0,len(features),8)])
                return m.score(z,dataset),z[:,:37].argmax(1)*10-180
            scores={}
            original=None
            for mode,f,geo,ds in [
                ("normal",data["f"],data["m"],data),("zero",data["f"],np.zeros_like(data["m"]),data),
                ("geometry",data["f"],data["m"][:,perm],data),("audio",pf,data["m"],data),
                ("joint",pf,data["m"][:,perm],data),
                ("rotation",data["f"],R.mpe_batch(rotated).astype("f4"),dict(data,truth=truth))]:
                scores[mode],angles=evaluate(f,geo,ds)
                if mode=="normal":
                    original=angles
                if mode=="rotation":
                    scores[mode]["predicted_equivariance_mae"]=float(src.angle_error(angles,original+90).mean())
            result[arm]=scores
        m.save(dest/(label+".json"),result)


if __name__=="__main__":
    main()
