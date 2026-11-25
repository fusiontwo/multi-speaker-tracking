"""Create scoring hypotheses with the two author-provided TS-ASR alignment utilities."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

parser=argparse.ArgumentParser()
parser.add_argument('reference',type=Path)
parser.add_argument('diarization',type=Path)
parser.add_argument('output',type=Path)
parser.add_argument('--prefix',default='sdm_')
args=parser.parse_args()
from lhotse import CutSet
from lhotse.cut import MixedCut
root=(Path(__file__).resolve().parents[1]/'.artifacts').resolve()
src=root/'src/ts-asr/utils'
cuts=CutSet.from_file(args.reference)
expected={cut.id if isinstance(cut,MixedCut) else cut.recording_id for cut in cuts}
obs=json.loads((args.diarization/'recordings.json').read_text())
assert {args.prefix+r['uri'] for r in obs}==expected
args.output.parent.mkdir(exist_ok=True,parents=True)
if args.output.exists():raise FileExistsError(args.output)
with tempfile.TemporaryDirectory() as tmp:
    work=Path(tmp)
    rttm=work/'rttm';rttm.mkdir()
    for row in obs:
        uid=row['uri']
        (rttm/(args.prefix+uid+'.rttm')).symlink_to((args.diarization/(uid+'.rttm')).resolve())
    hyp=work/'hyp.jsonl.gz'
    subprocess.run([sys.executable,str(src/'prepare_diar_cutset_from_rttm_dir.py'),
        '--rttm_dir',str(rttm),'--lhotse_manifest_path',str(args.reference),'--out_manifest_path',str(hyp)],check=True)
    subprocess.run([sys.executable,str(src/'align_and_compute_der_between_cutsets.py'),
        '--ref_cutset',str(args.reference),'--hyp_cutset',str(hyp),'--hyp_cutset_out',str(args.output),'--collar','0.25'],check=True)
