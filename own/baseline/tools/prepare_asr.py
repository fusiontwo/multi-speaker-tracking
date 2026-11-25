"""Use the authors' Lhotse fork to build the scored test cutsets from raw assets."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

BASE = Path(__file__).resolve().parents[1]
ROOT = (BASE/'.artifacts').resolve()
sys.path.insert(0,str(ROOT/'src/lhotse-butf'))
sys.path.insert(0,str(ROOT/'src/mt-asr-data-prep/src'))
from lhotse import CutSet, fix_manifests
from lhotse.recipes import ami, notsofar1
from add_prefix import main as add_prefix


def build(rec,sup,mic,name):
    target=ROOT/'data/manifests'/name
    target.parent.mkdir(exist_ok=True,parents=True)
    cuts=CutSet.from_manifests(*fix_manifests(rec,sup))
    raw=target.with_name('unprefixed-'+target.name)
    cuts.to_file(raw)
    add_prefix(str(raw),str(target),mic)
    print(target,len(cuts),sum(len(c.supervisions) for c in cuts))


def make_ami():
    ids=set(ami.PARTITIONS['full-corpus-asr']['test'])
    rawdir=ROOT/'data/asr-ami'
    archive = ROOT/'docs/ami-anno.zip'
    lock = json.loads((BASE/'locks/ami-annotations.json').read_text())
    if archive.stat().st_size != lock['bytes'] or hashlib.sha256(archive.read_bytes()).hexdigest() != lock['sha256']:
        raise ValueError('Unexpected AMI manual annotation archive')
    with zipfile.ZipFile(archive) as z:
        for entry in z.infolist():
            p=Path(entry.filename)
            if entry.filename=='corpusResources/meetings.xml' or (
                    len(p.parts)==2 and p.parts[0] in ('words','segments') and p.name.split('.')[0] in ids):
                z.extract(entry,rawdir)
    annotation=ami.parse_ami_annotations(rawdir,normalize='none',keep_punctuation=True)
    for chan,mic in [('sdm','sdm'),('ihm','ihm-mix')]:
        files=[]
        for path in sorted((ROOT/'data/ami'/chan).glob('*.wav')):
            dest=rawdir/path.name.split('.')[0]/'audio'/path.name
            dest.parent.mkdir(parents=True,exist_ok=True)
            if not dest.exists():
                dest.symlink_to(path)
            files.append(dest)
        rec=ami.prepare_audio_single(files,mic)
        assert {r.id for r in rec} == ids
        build(rec,ami.prepare_supervision_other(rec,annotation),mic,
              'ami/ami-'+mic+'_cutset_test.jsonl.gz')


def make_nsf():
    version='240629.1_eval_small_with_GT'
    directory=ROOT/'data/nsf-audio/benchmark-datasets/eval_set'/version/'MTG'
    assert len(list(directory.glob('*/sc_*/ch0.wav')))==160
    sc,_=notsofar1.process_data(directory,word_level=False,create_word_alignment=True)
    rec,sup=CutSet.from_cuts(sc).decompose()[:2]
    build(rec,sup,'sdm','notsofar1/notsofar1_sdm_eval_set_'+version+'_cutset.jsonl.gz')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('corpus',choices=['ami','nsf'])
    args=parser.parse_args()
    (make_ami if args.corpus=='ami' else make_nsf)()
