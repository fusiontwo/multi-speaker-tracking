"""Resident, frozen SpatialNet. Only requested audio prefixes cross this process boundary."""
import contextlib
import json
import sys
import numpy as np
import soundfile as sf
import torch
from common import BASE, digest
from baselines.spatialnet.system import load_trained

def main():
    weight=BASE/'results/metrics/spatialnet_full_source_recovery/epoch_001.pt'
    assert digest(weight)=='c8171efb401ba7e7f436bb48d392921a28e8bd41c6c8a3ef5fd8178838a50c8c'
    wire=sys.stdout.buffer
    with contextlib.redirect_stdout(sys.stderr):
        net,state=load_trained(str(weight),'cuda');net.eval()
        receipt=json.loads(weight.with_suffix('.json').read_text())
        assert receipt['updates']==10000 and state['epoch']==receipt['epoch'] and receipt['checkpoint_sha256']==digest(weight)
        wire.write(b'READY\n');wire.flush()
        with torch.inference_mode():
            for line in sys.stdin:
                job=json.loads(line);end=(job['block']+1)*16000
                start=max(0,end-64000)
                x=np.stack([sf.read(p,start=start,stop=end,dtype='float32')[0] for p in job['files']])
                if x.shape[1]<64000:x=np.pad(x,((0,0),(64000-x.shape[1],0)))
                y=net(torch.from_numpy(x).unsqueeze(0).cuda())[0,:,-16000:].cpu().numpy().astype('<f4')
                assert y.shape==(2,16000) and np.isfinite(y).all()
                wire.write(y.tobytes());wire.flush()


if __name__=='__main__':main()
