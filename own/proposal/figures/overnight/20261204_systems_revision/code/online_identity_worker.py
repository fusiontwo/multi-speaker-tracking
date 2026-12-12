"""Warm local identity stage used for directly timed two-process whole-pipeline trials."""
from shared import *
import socket,time,tempfile
import numpy as np,torch
from scipy.special import softmax
from speechbrain.inference.speaker import EncoderClassifier
from common.data_adapters.audio_features import unit,load,notsofar,distance
torch.set_num_threads(1);torch.manual_seed(SEED)
cfg=readj(src(14)/'endpoint_config.json');cut=readj(RES/'sparse_track_design.json')['chosen'];cut=np.inf if cut=='always' else float(cut)
vprof=readj(ROOT/'acoustic-only/results/enrollment.json');sprof=readj(ROOT/'spatial-only/results/enrollment.json')
array=notsofar()
sock=socket.socket(fileno=int(sys.argv[1]));wire=sock.makefile('rwb')
def send(x):wire.write((json.dumps(x)+'\n').encode());wire.flush()
def execute(rec,tracks,method):
    mid=rec['meeting_id'];roster=sorted(vprof[mid]);vs=[unit(np.array(vprof[mid][s]['centroid'],np.float32)) for s in roster];dirs=np.array([sprof[mid][s]['representative_deg'] for s in roster])
    bounds=sorted({t for q in tracks for t in (q['a'],q['b'])});weights={};out=[];nc=ns=0
    for a,b in zip(bounds,bounds[1:]):
        active=sorted({q['speaker'] for q in tracks if q['a']<b and q['b']>a})
        if not active:continue
        call=method=='single_gate';votes=None
        if method=='dev_stopping' and len(active)==1:
            votes=weights.setdefault(active[0],np.zeros(len(roster)));top=np.sort(votes)[-2:];call=top[-1]==0 or np.diff(top)[0]<cut
        if call:
            w=load(rec['channels'][:1],a,b);w=np.pad(w,((0,max(0,1024-len(w))),(0,0)));nc+=1
            with torch.inference_mode():emb=unit(net.encode_batch(torch.from_numpy(np.ascontiguousarray(w[:,0]))[None,:],normalize=False).flatten().numpy())
            c=np.array([float(emb@v) for v in vs]);rank=np.argmax(c);margin=np.diff(np.sort(c)[-2:])[0]
            if votes is not None:votes[rank]+=(b-a)*margin
        if method=='single_gate':
            if margin<cfg['margin_threshold']:
                y=load(rec['channels'][1:],a,b);y=np.pad(y,((0,max(0,1024-len(y))),(0,0)))
                s=distance(array(np.column_stack([w,y])),dirs);rank=np.argmax(softmax(c/cfg['voice_temp'])+softmax(-s/cfg['spatial_temp']));ns+=1
            pred=[roster[rank]]
        else:pred=[roster[np.argmax(weights[j])] if j in weights and weights[j].max()>0 else 'anonymous_'+j for j in active]
        out.append(' '.join(pred))
    return dict(labels=out,voice=nc,spatial=ns)
with tempfile.TemporaryDirectory() as tmp:
    ck=ROOT/'acoustic-only/checkpoint';net=EncoderClassifier.from_hparams(source=str(ck),savedir=tmp,overrides={'pretrained_path':str(ck)},run_opts={'device':'cpu'})
    with torch.inference_mode():net.encode_batch(torch.zeros((1,16000)),normalize=False)
    send({'ready':True})
    for line in wire:
        r=json.loads(line);c=time.process_time_ns();out=execute(r['rec'],r['tracks'],r['method']);out['worker_cpu_s']=(time.process_time_ns()-c)/1e9;send(out)
