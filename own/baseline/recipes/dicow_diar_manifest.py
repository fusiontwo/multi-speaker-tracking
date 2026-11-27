"""Prepare the predicted-speaker cutset consumed by the released TS-ASR decoder."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

parser=argparse.ArgumentParser()
parser.add_argument('reference',type=Path)
parser.add_argument('diarization',type=Path)
parser.add_argument('output',type=Path)
parser.add_argument('--prefix',default='sdm_')
parser.add_argument('--align-for-diagnostic', action='store_true',
                    help='Write the optional reference-aligned output for a separate diagnostic.')
args=parser.parse_args()
from lhotse import CutSet
from lhotse.cut import MixedCut
root=(Path(__file__).resolve().parents[1]/'.artifacts').resolve()
src=root/'src/ts-asr/utils'
align_python=root/'env/data-alignment/bin/python'
cuts=CutSet.from_file(args.reference)
expected={cut.id if isinstance(cut,MixedCut) else cut.recording_id for cut in cuts}
obs=json.loads((args.diarization/'recordings.json').read_text())
assert len(obs)==len(expected) and {args.prefix+r['uri'] for r in obs}==expected
args.output.parent.mkdir(exist_ok=True,parents=True)
writer_lock=args.output.with_name(args.output.name+'.lock').open('a')
fcntl.flock(writer_lock,fcntl.LOCK_EX)
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
receipt=args.output.with_name(args.output.name+'.receipt.json')
identity=dict(reference_sha256=digest(args.reference),prefix=args.prefix,
              inputs_sha256=digest(args.diarization/'recordings.json'))
if not args.align_for_diagnostic:
    identity.update(speaker_ids='predicted RTTM',
                    converter_sha256=digest(src/'prepare_diar_cutset_from_rttm_dir.py'))
for r in obs:
    assert digest(args.diarization/(r['uri']+'.rttm'))==r['output_sha256']
if args.output.exists():
    if not receipt.is_file():raise FileExistsError(args.output)
    assert json.loads(receipt.read_text())==dict(**identity,output_sha256=digest(args.output))
    raise SystemExit(0)
with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
    work=Path(tmp)
    rttm=work/'rttm';rttm.mkdir()
    for row in obs:
        uid=row['uri']
        (rttm/(args.prefix+uid+'.rttm')).symlink_to((args.diarization/(uid+'.rttm')).resolve())
    hyp=work/'hyp.jsonl.gz'
    subprocess.run([sys.executable,str(src/'prepare_diar_cutset_from_rttm_dir.py'),
        '--rttm_dir',str(rttm),'--lhotse_manifest_path',str(args.reference),'--out_manifest_path',str(hyp)],
        env=dict(os.environ, TMPDIR=str(work)), check=True)
    result=hyp
    if args.align_for_diagnostic:
        result=work/'aligned.jsonl.gz'
        subprocess.run([str(align_python),str(src/'align_and_compute_der_between_cutsets.py'),
            '--ref_cutset',str(args.reference),'--hyp_cutset',str(hyp),'--hyp_cutset_out',str(result),'--collar','0.25'],check=True)
    assert list(CutSet.from_file(result).ids)==list(cuts.ids)
    pending=work/'receipt.json'
    pending.write_text(json.dumps(dict(**identity,output_sha256=digest(result)),indent=2)+'\n')
    pending.replace(receipt)
    result.replace(args.output)
