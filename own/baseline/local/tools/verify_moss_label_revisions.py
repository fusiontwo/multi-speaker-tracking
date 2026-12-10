"""Trace the published evaluation labels across Hub revisions and isolate their effect on fixed transcripts."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import tarfile
from urllib.request import urlopen
import statistics

import soundfile as sf

from verify_moss_corpus_reducer import appendix_text, clean_no_speaker, cp_cer_stats, _char_stats, sha, lock as scorer_lock
from benchmarks.metrics.transcribe_diarize_metrics import split_clean_by_speaker

base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
cache = root / 'docs/moss-evaluation-label-history'
inputs = base / 'evidence/inputs'
metadata = 'validation/metadata.jsonl'
counts = {'movies': 800, 'google': 25}
previous = {'movies': 'b07567deb0c0e77e83a877c06da3766259eff281', 'google': 'de30ff46354cda86b9de5e71605e07dbcbc49b3a'}
folders = {'movies': ['moss-movies-paper', 'moss-movies-independent'], 'google': ['moss-google']}


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def get(url, path, acquire):
    if not path.exists():
        if not acquire:
            raise FileNotFoundError(f'Run with --acquire to fetch {url}')
        with urlopen(url, timeout=60) as response:
            body = response.read()
        path.parent.mkdir(parents=True, exist_ok=True)
        pending = path.with_suffix(path.suffix + '.pending')
        pending.write_bytes(body)
        pending.replace(path)
    return path


def revision_data(key, acquire):
    locked = read(base / 'locks' / f'moss-{key}.json')
    repo = locked['id']
    head = locked['sha']
    api = f'https://huggingface.co/api/datasets/{repo}'
    history_path = get(f'{api}/commits/{head}', cache / f'{key}-{head}.history.json', acquire)
    history = read(history_path)
    assert [x['id'] for x in history[:2]] == [head, previous[key]] and len(history) == 3
    gold = {r['rfilename']: r['lfs']['sha256'] for r in locked['files'] if r['rfilename'].startswith('validation/audio/')}
    assert len(gold) == counts[key]
    report, versions = [], {}
    for item in history:
        rev = item['id']
        tree_path = get(f'{api}/revision/{rev}?blobs=true', cache / f'{key}-{rev}.tree.json', acquire)
        tree = read(tree_path)
        assert tree['sha'] == rev and tree['id'] == repo
        files = {r['rfilename']: r for r in tree['siblings']}
        audio = {p:r['lfs']['sha256'] for p,r in files.items() if p.startswith('validation/audio/')}
        info = dict(revision=rev, date=item['date'], title=item['title'], tree_sha256=sha(tree_path), audio_files=len(audio))
        if metadata in files:
            assert audio == gold
            url = f'https://huggingface.co/datasets/{repo}/resolve/{rev}/{metadata}'
            path = get(url, cache / f'{key}-{rev}.jsonl', acquire)
            body = path.read_bytes()
            assert len(body) == files[metadata]['size']
            assert hashlib.sha1(f'blob {len(body)}\0'.encode() + body).hexdigest() == files[metadata]['blobId']
            records = list(map(json.loads, body.splitlines()))
            labels = {r['file_name']:r['transcription'] for r in records}
            assert len(records) == len(labels) == counts[key] and {'validation/'+k for k in labels} == gold.keys()
            info.update(url=url, metadata_sha256=digest(body), metadata_git_blob=files[metadata]['blobId'])
            versions[rev] = labels
            if rev == head:
                assert body == (root / 'data' / f'moss-{key}' / metadata).read_bytes()
        else:
            assert not audio and rev == history[-1]['id']
        report.append(info)
    return versions[previous[key]], versions[head], gold, dict(repo=repo, history_url=f'{api}/commits/{head}',
        history_sha256=sha(history_path), revisions=report, audio_manifest_sha256=digest(json.dumps(gold,sort_keys=True).encode()))


def clean(text):
    text = appendix_text(text)
    return clean_no_speaker(text), sorted(split_clean_by_speaker(text, implicit_single_speaker=False).values())


def errors(label, text):
    ref, hyp = map(appendix_text, (label, text))
    c = _char_stats(clean_no_speaker(ref), clean_no_speaker(hyp))
    p = cp_cer_stats(ref, hyp)
    return dict(cer_errors=c.errors, cer_chars=c.ref_chars, cp_errors=p.errors, cp_chars=p.ref_chars, cp_valid=p.valid)


def trace_bracket(uid, original, revised, prediction):
    paper = read(base / 'locks/moss-paper-prompts.json')
    archive = root / 'docs/moss-v7-source.tar.gz'
    assert sha(archive) == paper['archive_sha256']
    with tarfile.open(archive) as source:
        tex = source.extractfile('paper.tex').read()
    assert digest(tex) == paper['paper_tex_sha256']
    assert br'\textbackslash[(?!S\textbackslash d+\textbackslash]).*?\textbackslash]' in tex
    tag, = re.finditer(r'\[S\d+(?=[A-Za-z])', original)
    assert not re.search(r'\[S\d+(?=[A-Za-z])', revised)
    inserted = original[:tag.end()] + ']' + original[tag.end():]
    labels = {'published_before':original, 'one_bracket_inserted':inserted, 'published_after':revised}
    return dict(sample=uid, selection='First reference whose normalized content changed, before reading predictions',
                intervention='Insert only the closing bracket after the malformed speaker label in the older reference',
                tag=tag.group(), character_offset=tag.end(), paper=paper['source'], tex_sha256=digest(tex),
                prediction_sha256=digest(prediction.encode()), cases={name:dict(
                    reference_sha256=digest(label.encode()), appendix_sha256=digest(appendix_text(label).encode()),
                    **errors(label, prediction)) for name,label in labels.items()})


def summarize(rows):
    total = Counter()
    for row in rows:
        total.update({key:int(value) for key,value in row.items()})
    result = dict(totals=dict(total))
    for prefix in ('cer', 'cp'):
        n = total[prefix+'_chars']
        result[prefix+'_percent'] = 100 * total[prefix+'_errors'] / n if n else None
    result['release_eligible_CER_percent'] = (100 * sum(r['cer_errors'] for r in rows if r['cer_chars']) /
                                              total['cer_chars'] if total['cer_chars'] else None)
    result['delta_cp_pp'] = (result['cp_percent'] - result['cer_percent']
                             if result['cp_percent'] is not None and result['cer_percent'] is not None else None)
    return result


def compare(key, pilot, acquire):
    old, new, audio, source = revision_data(key, acquire)
    changed = sorted(uid for uid in new if old[uid] != new[uid])
    unchanged = sorted(new.keys() - set(changed))
    # The controls are selected from annotation differences before reading model predictions.
    edited = [uid for uid in changed if clean(old[uid]) != clean(new[uid])]
    selected = list(dict.fromkeys(changed[:1] + unchanged[:1] + edited[:1])) if pilot else list(new)
    runs = {name:read(root / 'outputs' / name / 'score.json') for name in folders[key]}
    predictions = {name:{r['sample']:r for r in run['inputs']} for name,run in runs.items()}
    scores = {name:{r['sample']:r for r in run['appendix']['samples']} for name,run in runs.items()}
    assert all(rows.keys() == new.keys() for rows in [*predictions.values(), *scores.values()])
    details = {}
    control = {}
    for uid in selected:
        waveform = root / 'data' / f'moss-{key}' / 'validation' / uid
        waveform_sha = sha(waveform)
        assert waveform_sha == audio['validation/'+uid]
        info = sf.info(waveform)
        traces, transcripts = {}, []
        for name, indexed in predictions.items():
            receipt = indexed[uid]
            pred = root / 'outputs' / name / receipt['prediction']
            output = read(pred)
            assert sha(pred) == receipt['prediction_sha256'] and waveform_sha == receipt['audio_sha256'] == output['input_sha256']
            assert output['file_name'] == uid
            traces[name] = sha(pred)
            transcripts.append(output['raw_text'])
        assert len(set(transcripts)) == 1
        text = transcripts[0]
        if key == 'movies' and uid == edited[0]:
            control = trace_bracket(uid, old[uid], new[uid], text)
        newer = errors(new[uid], text)
        for indexed in scores.values():
            assert dict(sample=uid, **newer) == indexed[uid]
        older = errors(old[uid], text) if old[uid] != new[uid] else newer
        a, b = clean(old[uid]), clean(new[uid])
        details[uid] = dict(audio_sha256=waveform_sha, duration_s=info.frames/info.samplerate,
            receipt_sha256=traces, transcript_sha256=digest(text.encode()),
            old_reference_sha256=digest(old[uid].encode()), current_reference_sha256=digest(new[uid].encode()),
            changed_raw=old[uid]!=new[uid], changed_text=a[0]!=b[0], changed_speaker_streams=a[1]!=b[1],
            before=older, after=newer)
    aggregate = {v:summarize([r[v] for r in details.values()]) for v in ('before', 'after')}
    if not pilot:
        for run in runs.values():
            assert aggregate['after']['cer_percent'] == run['appendix']['cer_no_spk']
            assert aggregate['after']['cp_percent'] == run['appendix']['cp_cer']
    for variant,summary in aggregate.items():
        durations = [r['duration_s'] for r in details.values() if r[variant]['cp_valid']]
        summary['eligible_audio_duration_s'] = (dict(minimum=min(durations), maximum=max(durations), mean=statistics.mean(durations))
                                               if durations else None)
    eligibility = Counter((r['before']['cp_valid'],r['after']['cp_valid']) for r in details.values())
    changes = {}
    for mode, grouping in [('text','changed_text'),('speaker_streams','changed_speaker_streams'),('raw_annotation','changed_raw')]:
        changed_rows = [r for r in details.values() if r[grouping]]
        changes[mode] = dict(count=len(changed_rows), delta_counts={k:sum(r['after'][k]-r['before'][k] for r in changed_rows)
            for k in ('cer_errors','cer_chars','cp_errors','cp_chars')})
    return dict(source=source, available=len(new), examined=len(selected), available_changed_metadata=len(changed),
        changed_text=sum(r['changed_text'] for r in details.values()),
        changed_speaker_streams=sum(r['changed_speaker_streams'] for r in details.values()),
        run_score_sha256={name:sha(root/'outputs'/name/'score.json') for name in runs},
        aggregate=aggregate, changes=changes, first_edited_markup_control=control,
        cp_eligibility={f'{a}_to_{b}':v for (a,b),v in sorted(eligibility.items())}, recordings=details)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--acquire', action='store_true')
    p.add_argument('--pilot', action='store_true')
    args = p.parse_args()
    report = dict(scope='Same original raw-audio inference and scorer per condition. Only the released reference revision changes. '
                        'Movies compares transcripts from two installations. Podcast uses the completed primary run. '
                        'The collaborator dataset does not identify which annotation the paper evaluated.',
                  scorer=scorer_lock, corpora={})
    for key in counts:
        result = compare(key, args.pilot, args.acquire)
        report['corpora'][key] = result
        print(key,result['examined'],result['available_changed_metadata'],result['changed_text'],result['changed_speaker_streams'],result['aggregate'],flush=True)
    dest = inputs / ('moss-evaluation-label-history' + ('-pilot' if args.pilot else '') + '.json')
    pending = dest.with_suffix('.pending')
    pending.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    pending.replace(dest)


if __name__ == '__main__':
    main()
