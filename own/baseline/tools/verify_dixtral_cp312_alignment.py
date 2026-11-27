"""Verify the checkpoint-era jiwer scorer on CPython 3.12 without modifying the running model installations."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from urllib.request import urlopen


base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
inputs=base/'evidence/inputs'
work=root/'staging/dixtral-rapidfuzz-cp312'


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    with p.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    from jiwer import compute_measures
    from rapidfuzz.distance import Levenshtein
    import rapidfuzz
    assert sys.version_info[:2]==(3,12) and rapidfuzz.__version__=='2.13.7'
    assert Path(rapidfuzz.__file__).is_relative_to(work/'overlay')
    assert Levenshtein.editops.__module__=='rapidfuzz.distance.metrics_cpp'
    prior=subprocess.check_output([sys.executable,'-c',
        "from rapidfuzz.distance import Levenshtein\ntry: Levenshtein.editops('aaab','baa')\nexcept NotImplementedError: print(Levenshtein.editops.__module__)"],
        env={k:v for k,v in os.environ.items() if k not in ('PYTHONPATH','RAPIDFUZZ_IMPLEMENTATION')},text=True)
    assert prior.strip()=='rapidfuzz.distance.Levenshtein_py'
    source=work/'rapidfuzz-2.13.7.tar.gz'
    with urlopen('https://pypi.org/pypi/RapidFuzz/2.13.7/json',timeout=30) as response:
        index=json.load(response)['urls']
    dist,=[r for r in index if r['packagetype']=='sdist']
    assert sha(source)==dist['digests']['sha256'] and source.stat().st_size==dist['size']
    assert not any('cp312-cp312' in r['filename'] and 'linux' in r['filename'] for r in index)
    generated={}
    unchanged={}
    with tarfile.open(source) as archive:
        for m in archive:
            p=Path(m.name)
            if not m.isfile() or p.suffix not in ('.cxx','.pxd','.pyx','.pxi','.cpp','.hpp','.h','.py'):
                continue
            original=hashlib.sha256(archive.extractfile(m).read()).hexdigest()
            actual=sha(work/'regenerated'/p)
            if p.suffix=='.cxx':
                generated[m.name]=dict(original=original,regenerated=actual)
            else:
                assert original==actual,m.name
                unchanged[m.name]=actual
    assert len(generated)==5
    source_error='_PyCFrame’ has no member named ‘use_tracing'
    assert source_error in (work/'upstream-build.log').read_text()
    wheel,=(work/'rebuilt').glob('*.whl')
    verified=read(inputs/'dixtral-lsmix1-references-2620.json')
    folder=root/'outputs/dixtral-asr-lsmix-1-primary'
    counts=dict(words=0,hits=0,substitutions=0,deletions=0,insertions=0)
    scored=set()
    for record in sorted(folder.glob('group-*/attempt-*/completed.json')):
        csv_file,=record.parent.glob('decode/**/all_session_wer.csv')
        for uid,hashes in read(record)['transcript_sha256'].items():
            assert uid not in scored
            scored.add(uid)
            ref,hyp=[csv_file.parent/'wer'/uid/name for name in ('ref.json','tcp_wer_hyp.json')]
            row=verified['rows']['primary'][uid]
            assert list(map(sha,(ref,hyp)))==hashes==row['ref_hyp_sha256']==verified['rows']['independent'][uid]['ref_hyp_sha256']
            text=[' '.join(seg['words'] for seg in sorted(read(p),key=lambda s:s['start_time'])) for p in (ref,hyp)]
            aligned=compute_measures(*text)
            assert row['errors']==sum(aligned[k] for k in ('substitutions','deletions','insertions'))
            assert row['words']==sum(aligned[k] for k in ('hits','substitutions','deletions'))
            counts['words']+=row['words']
            for k in ('hits','substitutions','deletions','insertions'):
                counts[k]+=aligned[k]
    assert len(scored)==2620 and counts['words']==53116
    result=dict(python=sys.executable,published_source_url=dist['url'],sdist_sha256=sha(source),
                regenerated_cpp=generated,unmodified_sources=len(unchanged),
                unchanged_source_inventory_sha256=hashlib.sha256(json.dumps(unchanged,sort_keys=True).encode()).hexdigest(),
                cython=subprocess.check_output([str(root/'env/dixtral-gpu/bin/cython'),'--version'],text=True).strip(),
                original_error=source_error,original_build_log_sha256=sha(work/'upstream-build.log'),
                regenerated_build_log_sha256=sha(work/'regenerated-build.log'),wheel_sha256=sha(wheel),
                before_backend=prior.strip(),after_backend=Levenshtein.editops.__module__,
                corrected_two_recording_replay_log_sha256=sha(work/'exact-cp312-historical-replay.log'),
                original_gpu_token_control_sha256=sha(inputs/'dixtral-asr-normalization-cuda.json'),
                original_paired_asr_sha256=sha(inputs/'dixtral-lsmix1-references-2620.json'),
                scored_equal_hypotheses=len(scored),counts=counts,
                scope='The CPython 3.12 compatibility control changes Cython-generated bindings. It replays saved two-recording Torch 2.10 tensors and checks word errors for both matching Torch 2.8 transcripts on the full single-speaker set. No new inference is counted.')
    path=inputs/'dixtral-cp312-edit-alignment.json'
    if path.is_file():
        old=read(path)
        # Hosts and build logs may differ on a clean rebuild. Preserve the original record.
        for key in ('sdist_sha256','unchanged_source_inventory_sha256','counts','scored_equal_hypotheses','before_backend','after_backend'):
            assert result[key]==old[key]
    else:
        path.write_text(json.dumps(result,indent=2)+'\n')
    print(len(scored),counts,flush=True)


if __name__=='__main__':
    main()
