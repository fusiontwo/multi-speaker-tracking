"""AMI SDM / IHM: local audio, reference (pyannote only_words) and UEM versus the authors' published
AMI-SDM / AMI .SpeakerDiarization.Benchmark posteriors and frame targets (aplaquet/IS2024-powerset-calibration @f16484d;
columns uem, out_0, ref_*, uri fetched by byte range).  Same method as posterior_check.py.
Run: CUDA_VISIBLE_DEVICES= nice -n 19 <env/community python> -I ami_posterior_check.py <repo> <NPZ dir> <CKPT> <safe_ckpt dir> <out.json>
"""
import json, sys
from pathlib import Path
import numpy as np, soundfile as sf, torch
BASE = Path(sys.argv[1]).resolve(); NPZ = Path(sys.argv[2]); CKPT = sys.argv[3]; sys.path.insert(0, sys.argv[4]); OUT = Path(sys.argv[5])
from safe_ckpt import load  # noqa
from pyannote.core import Segment  # noqa
from pyannote.database.util import load_rttm, load_uem  # noqa
from pyannote.audio.models.segmentation import PyanNet  # noqa
torch.set_num_threads(2)
ck = load(CKPT); hp = ck['hyper_parameters']
model = PyanNet(sincnet=hp['sincnet'], lstm=hp['lstm'], linear=hp['linear'], sample_rate=16000, num_channels=1)
model.specifications = ck['pyannote.audio']['specifications']; model.build(); model.load_state_dict(ck['state_dict'], strict=True)
model.activation = torch.nn.Softmax(dim=-1); model.eval()
DUR, NF, STEP, SR = 5.0, 293, 1.25, 16000; W, S = 80000, 20000
O = (BASE / '.artifacts/outputs').resolve()
res = {}
for corpus, run in (('ami_sdm', 'community-benchmark-sdm'), ('ami', 'community-benchmark-ihm')):
    prot = O / run / 'protocol'; uem = load_uem(str(prot / 'test.uem')); per = {}
    for uri in sorted(json.load(open(NPZ / corpus / 'index.json'))['files']):
        pub = np.load(NPZ / corpus / f'{uri}.npz'); n = len(pub['uem']) // NF
        ref = load_rttm(str(prot / 'truth' / f'{uri}.rttm'))[uri].crop(uem[uri]); labels = sorted(ref.labels())
        um = uem[uri].support().to_annotation(); um = um.rename_labels(mapping={l: 'u' for l in um.labels()})
        rd = ud = 0
        for i in range(n):
            ext = Segment(i * STEP, i * STEP + DUR)
            mine = ref.discretize(support=ext, resolution=DUR / NF, duration=DUR, labels=labels).data > 0.5
            p = np.stack([pub[f'ref_{k}'][i * NF:(i + 1) * NF] for k in range(len(labels))], -1)
            rd += int((mine != p).sum())
            ud += int(((um.discretize(support=ext, resolution=DUR / NF, duration=DUR, labels=['u']).data[:, 0] > 0.5) != pub['uem'][i * NF:(i + 1) * NF].astype(bool)).sum())
        idx = list(range(0, 12)) + [n // 2, n // 2 + 1]
        audio = next((prot / 'audio').glob(uri + '.*')).resolve()
        with sf.SoundFile(audio) as f:
            xs = []
            for i in idx:
                f.seek(i * S); xs.append(f.read(W, dtype='float32'))
        with torch.inference_mode():
            out = model(torch.from_numpy(np.stack(xs)[:, None, :])).numpy()[..., 0]
        d = np.abs(out - pub['out_0'].reshape(n, NF)[idx])
        per[uri] = dict(chunks=n, labels=len(labels), ref_frames_differing=rd, uem_frames_differing=ud, out0_mean_abs=float(d.mean()), out0_max_abs=float(d.max()))
        print(corpus, uri, per[uri], flush=True)
    res[corpus] = dict(per_file=per, ref_frames_differing_total=sum(v['ref_frames_differing'] for v in per.values()),
                       uem_frames_differing_total=sum(v['uem_frames_differing'] for v in per.values()),
                       out0_mean_abs_max=max(v['out0_mean_abs'] for v in per.values()), files=len(per))
    print(corpus, {k: v for k, v in res[corpus].items() if k != 'per_file'}, flush=True)
OUT.write_text(json.dumps(res, indent=1) + '\n')
