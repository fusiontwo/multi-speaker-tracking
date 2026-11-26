"""Check the published four-speaker IDs against Hitachi's recipe and Kaldi's actual split_scp."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
from urllib.request import urlopen

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
upstream='b851eecd8d7a966487ed3e4ff934a1581a73cc9e'
kaldi='4bbacd0e3f38a943abdc1add3050551ca5194916'
kaldi_sha='6797d257b5cec5f06e257eec642549daf566e27b56aa10811e6c45fb5561f7fc'
kaldi_url=f'https://raw.githubusercontent.com/kaldi-asr/kaldi/{kaldi}/egs/wsj/s5/utils/split_scp.pl'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify(acquire):
    repo=root/'src/hitachi-eend-data-recipe'
    if acquire and not (repo/'.git').exists():
        subprocess.run(['git','init',repo],check=True)
        subprocess.run(['git','-C',repo,'fetch','--depth=1','https://github.com/hitachi-speech/EEND.git',upstream],check=True)
        subprocess.run(['git','-C',repo,'checkout','--detach',upstream],check=True)
    def source(path):
        return subprocess.check_output(['git','-C',repo,'show',upstream+':'+path])
    upstream_files=['egs/callhome/v1/run_prepare_shared.sh','egs/callhome/v1/run_prepare_shared_eda.sh',
                    'eend/bin/random_mixture.py','eend/bin/make_mixture.py']
    blobs={p:source(p) for p in upstream_files}
    for p in upstream_files[:2]:
        for line in ('nj=100','utils/split_scp.pl','for dset in swb_sre_tr swb_sre_cv;', 'n_mixtures=500'):
            assert line.encode() in blobs[p]
    assert b"'mix_{:07d}'.format(it + 1)" in blobs[upstream_files[2]]
    assert b"parser.add_argument('--random_seed', type=int, default=777," in blobs[upstream_files[2]]
    tree=subprocess.check_output(['git','-C',repo,'ls-tree','-r','--name-only',upstream],text=True).splitlines()
    assert not any('swb_sre_ts_ns4_beta9_500' in file for file in tree)
    splitter=root/'docs/lseend-kaldi-split/split_scp.pl'
    if acquire and not splitter.exists():
        splitter.parent.mkdir(exist_ok=True,parents=True)
        with urlopen(kaldi_url,timeout=45) as reply:
            blob=reply.read()
        assert sha(blob)==kaldi_sha
        splitter.write_bytes(blob)
    assert sha(splitter.read_bytes())==kaldi_sha
    release=json.loads((base/'evidence/inputs/lseend-simulation-two-examples.json').read_bytes())
    with tempfile.TemporaryDirectory() as directory:
        work=Path(directory)
        identifiers=work/'ids'
        identifiers.write_text(''.join(f'mix_{i:07d}\n' for i in range(1,501)))
        shards=[work/f'{i:03d}.scp' for i in range(1,101)]
        subprocess.run(['perl',str(splitter),str(identifiers),*map(str,shards)],check=True)
        split={uid:i for i,part in enumerate(shards,1) for uid in part.read_text().splitlines()}
        assert len(split)==500 and all(len(p.read_text().splitlines())==5 for p in shards)
    matches=[]
    for row in release['records']:
        match=re.fullmatch(r'.*_swb_sre_ts_ns4_beta9_500_(\d+)_(mix_\d{7})',row['uid'])
        assert match and split[match[2]]==int(match[1])
        matches.append(dict(uid=row['uid'],expected_job=int(match[1]),actual_split_job=split[match[2]],
                            released_rttm_sha256=row['reference_sha256']))
    result=dict(recipe='https://github.com/hitachi-speech/EEND',commit=upstream,files={k:sha(v) for k,v in blobs.items()},
                splitter_url=kaldi_url,splitter_sha256=kaldi_sha,observed_shards=matches,
                split_assignments_sha256=sha(json.dumps(split,sort_keys=True).encode()),upstream_tree_files=len(tree),
                upstream_data_names=['swb_sre_tr','swb_sre_cv'],release_test_name='swb_sre_ts_ns4_beta9_500',
                upstream_default_rng_seed=777,ls_eend_test_seed_verified=False,
                requested_asset='Original .work/mixture_swb_sre_ts_ns4_beta9_500.scp, ordered source split with source segments and corresponding telephone speech, room responses and noise files.',
                scope='Tests only the numerical mixture ID and job portion of the two released RTTM names. The upstream script does not create the ts split in those filenames.')
    (base/'evidence/inputs/lseend-simulation-source-recipe.json').write_text(json.dumps(result,indent=2)+'\n')
    print(matches,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--acquire',action='store_true')
    verify(parser.parse_args().acquire)
