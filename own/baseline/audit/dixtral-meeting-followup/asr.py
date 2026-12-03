"""Rescore archived segments, reconstruct masks and test recording-level ordering."""
import ast
from collections import Counter, defaultdict
import csv
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
import hashlib
import logging
import sys
from types import SimpleNamespace

import meeteval
import numpy as np
import soundfile as sf
from lhotse import CutSet
from lhotse.cut import Cut
from rapidfuzz.distance import Levenshtein

from common import ART, EVIDENCE, MAN, OUT, QA_CUTS, SOURCE, jsonl, read, rel, sha, write

sys.path.insert(0, str(SOURCE / 'src'))
from txt_norm import get_text_norm


def mask_loader():
    # Execute only the three upstream methods. No processor, audio, text or model is needed.
    path = SOURCE / 'src/data/local_datasets.py'
    assert sha(path) == read(EVIDENCE / 'dixtral-speaker-masks.json')['official_dataloader_sha256']
    cls, = [c for c in ast.parse(path.read_text()).body
            if getattr(c, 'name', '') == 'TS_ASR_DatasetSuperclass']
    cls.body = [f for f in cls.body if getattr(f, 'name', '') in
                ('get_stno_mask', '_create_stno_masks', 'get_cut_spks')]
    assert len(cls.body) == 3
    scope = dict(np=np, Cut=Cut)
    exec(compile(ast.Module([cls], []), str(path), 'exec'), scope)
    loader = scope[cls.name]()
    loader.feature_extractor = SimpleNamespace(**read(ART / 'models/dixtral/preprocessor_config.json'))
    loader.model_features_subsample_factor = 2
    return loader


def mask_test(cut, intervals, loader, frame_energy=None, word_intervals=None):
    rate = cut.sampling_rate
    clean = replace(cut, custom=None, supervisions=[replace(s, text=None, alignment=None, custom=None)
                                                     for s in cut.supervisions])
    reverse = replace(clean, supervisions=clean.supervisions[::-1])
    assert Counter((s.speaker, round(s.start*rate), round(s.end*rate)) for s in clean.supervisions) == Counter(intervals)
    speakers = loader.get_cut_spks(clean)
    frames = (cut.num_samples + 479999) // 480000 * 1500
    active = {s: np.zeros(frames, bool) for s in speakers}
    edge = np.zeros(frames, bool)
    for speaker, begin, end in intervals:
        left, right = begin // 320, (end + 319) // 320
        active[speaker][left:right] = True
        for b in (left, right):
            edge[max(0, b-1):b+1] = True
    total = np.sum(list(active.values()), axis=0)
    if word_intervals is not None:
        word_active = {s: np.zeros(frames, bool) for s in speakers}
        for speaker, begin, end in word_intervals:
            left = max(0, begin // 320)
            right = min(frames, (end+319) // 320)
            if right > left:
                word_active[speaker][left:right] = True
        word_total = np.sum(list(word_active.values()),axis=0)
    result = {}
    for speaker in speakers:
        mask = loader.get_stno_mask(clean, speaker)
        assert np.array_equal(mask, loader.get_stno_mask(reverse, speaker))
        assert np.all(mask.sum(1) == 1)
        actual = mask.argmax(1).astype('uint8')
        integer = np.select([total == 0, active[speaker] & (total == 1), ~active[speaker]],
                            [0, 1, 2], default=3).astype('uint8')
        changes = actual != integer
        assert not np.any(changes & ~edge)
        result[speaker] = dict(frames=frames, different_edge_frames=int(changes.sum()),
                               stno_counts=np.bincount(actual, minlength=4).tolist(),
                               stno_sha256=hashlib.sha256(actual).hexdigest())
        if word_intervals is not None:
            a = word_active[speaker]
            comparison = np.select([word_total==0, a & (word_total==1), ~a], [0,1,2], default=3)
            result[speaker]['integer_turn_vs_word_frames'] = int(np.count_nonzero(integer!=comparison))
        if frame_energy is not None:
            classes = actual[:len(frame_energy)]
            target = frame_energy[classes == 1]
            other = frame_energy[classes == 2]
            # Fixed acoustic mic selector uses only complete 20 ms frames with exclusive speech.
            if len(target) and len(other) and other.mean() > 0:
                result[speaker]['target_to_other_power'] = float(target.mean()/other.mean())
    return result


def streams(rows):
    result = defaultdict(list)
    for row in sorted(rows, key=lambda r: r['start_time']):
        result[row['speaker']].extend(row['words'].split())
    return result


def cp(ref, hyp, **opts):
    if not hyp:
        hyp = [dict(session_id=ref[0]['session_id'], speaker='', words='', start_time=0, end_time=0)]
    score, = meeteval.wer.cpwer(meeteval.io.SegLST(ref), meeteval.io.SegLST(hyp), **opts).values()
    return score


def saved_pair(folder):
    return [meeteval.io.load(folder / name).segments for name in ('ref.json', 'tcp_wer_hyp.json')]


def run():
    logging.getLogger('meeteval').setLevel(logging.ERROR)
    protocol = read(EVIDENCE / 'dixtral-asr-protocol.json')
    parents = {r['id']: {s['id']: s for s in r['supervisions']}
               for r in jsonl(MAN / 'ami/ami-sdm_cutset_test.jsonl.gz')}
    assert sha(MAN/'ami/ami-sdm_cutset_test.jsonl.gz') == protocol['ami_original_sha256']
    origin = read(EVIDENCE/'nsf-microsoft-origin.json')
    gt_hash = {r['path']:r['sha256'] for r in origin['files']}
    qa_roster = read(EVIDENCE/'dixtral-eval-roster.json')['meetings']
    qa = {c.id: c for c in CutSet.from_file(QA_CUTS)}
    loader = mask_loader()
    normalizer = get_text_norm('whisper_nsf')
    meetings, results = [], {}
    for name, paper_key in [('ami-sdm', 'AMI SDM'), ('nsf', 'NOTSOFAR-1 Small-SDM')]:
        folder = OUT / f'dixtral-asr-torch210-{name}-primary'
        spec = protocol['table_3'][paper_key]
        manifest = MAN / spec['manifest']
        score = read(folder / 'score.json')
        assert sha(manifest) == score['manifest_sha256'] == spec['cutset_sha256']
        cuts = {c.recording.id: c for c in CutSet.from_file(manifest)}
        groups = defaultdict(list)
        seen = set()
        for group in score['groups']:
            attempt = folder / group['attempt']
            csvpath, = (attempt / 'decode').rglob('all_session_wer.csv')
            receipt = read(attempt / 'completed.json')
            assert sha(csvpath) == receipt['native_csv_sha256']
            with csvpath.open() as f:
                for row in csv.DictReader(f):
                    sid = row['session_id']
                    assert sid not in seen
                    seen.add(sid)
                    cut = cuts[sid]
                    directory = csvpath.parent / 'wer' / sid
                    ref, hyp = saved_pair(directory)
                    assert Counter((r['speaker'], r['words']) for r in ref) == Counter(
                        (s.speaker, normalizer(s.text)) for s in cut.supervisions)
                    measured = cp(ref, hyp)
                    counts = {k: getattr(measured, k) for k in ('errors','length','substitutions','deletions','insertions')}
                    assert counts == {k: int(row['cp_'+k]) for k in counts}
                    native_order = cp(ref, hyp, reference_sort=False, hypothesis_sort=False)
                    rr, hh = streams(ref), streams(hyp)
                    identities = sorted(set(rr) | set(hh))
                    rename = dict(zip(identities, identities[1:] + identities[:1]))
                    shuffled = cp(ref, [dict(r, speaker=rename[r['speaker']]) for r in reversed(hyp)])
                    assert shuffled.errors == measured.errors
                    same_id = sum(Levenshtein.distance(rr[s], hh[s]) for s in identities)
                    wav = cut.recording.sources[0].source
                    offset = round(cut.start * 16000)
                    energy = None
                    words = []
                    unaligned = 0
                    if name == 'ami-sdm':
                        meeting = sid.split('_')[1].split('-')[0]
                        bank = parents[cut.id.rsplit('-', 1)[0]]
                        intervals = []
                        for sup in cut.supervisions:
                            s = bank[sup.id]
                            start = Decimal(str(s['start']))
                            end = start + Decimal(str(s['duration']))
                            intervals.append((s['speaker'], round(start*16000)-offset, round(end*16000)-offset))
                            aligned = s.get('alignment',{}).get('word',[])
                            if not aligned:
                                unaligned += 1
                                words.append(intervals[-1])
                            for _,t,dur,*_ in aligned:
                                t = Decimal(str(t))
                                words.append((s['speaker'],round(t*16000)-offset,
                                              round((t+Decimal(str(dur)))*16000)-offset))
                        source = MAN / 'ami/ami-sdm_cutset_test.jsonl.gz'
                    else:
                        source = Path(wav).parent.parent / 'gt_transcription.json'
                        meeting = source.parent.name
                        raw_root = (ART/'data/nsf-audio').resolve()
                        assert sha(source) == gt_hash[str(source.relative_to(raw_root))]
                        assert sha(Path(wav)) == qa_roster[meeting][Path(wav).parent.name]['audio_file_sha256']
                        audio, sr = sf.read(wav, dtype='float32')
                        assert sr == 16000 and audio.shape == (cut.num_samples,)
                        energy = (audio[:len(audio)//320*320].reshape(-1,320)**2).mean(1, dtype='float64')
                        intervals = []
                        for s in read(source):
                            speaker = s['speaker_id']
                            intervals.append((speaker, round(Decimal(str(s['start_time']))*16000),
                                              round(Decimal(str(s['end_time']))*16000)))
                            aligned = s.get('word_timing',[])
                            if not aligned:
                                unaligned += 1
                                words.append(intervals[-1])
                            for _,t,end in aligned:
                                words.append((speaker,round(Decimal(str(t))*16000),round(Decimal(str(end))*16000)))
                        assert [(s.speaker,s.start,s.end) for s in qa[cut.id].supervisions] == [
                            (s.speaker,s.start,s.end) for s in cut.supervisions]
                    masks = mask_test(cut, intervals, loader, energy, words)
                    item = dict(cut=cut.id, recording=sid, start_sample=offset, audio=wav,
                                source_intervals=str(source), scored_files=rel(directory),
                                ref_sha256=sha(directory/'ref.json'), hyp_sha256=sha(directory/'tcp_wer_hyp.json'),
                                turns=len(intervals), turns_without_word_timing=unaligned, masks=masks, cp=counts, assignment=measured.assignment,
                                serialized_order_errors=native_order.errors, fixed_name_errors=same_id,
                                renamed_reversed_hyp_errors=shuffled.errors)
                    groups[meeting].append((item,rr,hh))
        assert seen == set(cuts) and len(seen) == spec['cuts']
        totals = Counter()
        for meeting, entries in sorted(groups.items()):
            entries.sort(key=lambda e: e[0]['start_sample'])
            counts = Counter()
            for item, _, _ in entries:
                counts.update(item['cp'])
                counts.update(turns=item['turns'], turns_without_word_timing=item['turns_without_word_timing'])
                counts.update({k:item[k] for k in ('serialized_order_errors','fixed_name_errors','renamed_reversed_hyp_errors')})
                for m in item['masks'].values():
                    counts.update(mask_frames=m['frames'], different_edge_frames=m['different_edge_frames'], targets=1,
                                  integer_turn_vs_word_frames=m['integer_turn_vs_word_frames'])
            if name == 'ami-sdm':
                # One permutation and free edit alignment across chronological chunk boundaries per meeting.
                pair = []
                for index in (1,2):
                    joined = defaultdict(list)
                    for entry in entries:
                        for s, words in entry[index].items():
                            joined[s].extend(words)
                    pair.append([dict(speaker=s, session_id=meeting, words=' '.join(words), start_time=0, end_time=0)
                                 for s,words in joined.items()])
                combined = cp(*pair)
                assert combined.length == counts['length']
                counts['whole_meeting_errors'] = combined.errors
            meetings.append(dict(dataset=name, meeting=meeting, counts=counts, cuts=[e[0] for e in entries]))
            totals.update(counts)
        assert (totals['errors'],totals['length']) == (score['cp_errors'],score['cp_length'])
        results[name] = dict(cuts=len(cuts), meetings=len(groups), counts=totals,
                             cpWER=100*totals['errors']/totals['length'], paper=spec['cpWER_percent'],
                             manifest=rel(manifest), manifest_sha256=sha(manifest), score_sha256=sha(folder/'score.json'))
    historical = read(EVIDENCE / 'dixtral-ami-sdm-mask-decoding.json')
    first = ART / historical['baseline']
    old = OUT / 'dixtral-mask-history-control/ami-sdm-gpu-asr-mask-history-control/attempt-001'
    control = []
    for root in (first,old):
        d, = root.rglob('wer/sdm_EN2002a-0-0')
        r,h = saved_pair(d)
        score = cp(r,h)
        control.append(dict(path=rel(d), ref_sha256=sha(d/'ref.json'), hyp_sha256=sha(d/'tcp_wer_hyp.json'),
                            errors=score.errors, length=score.length))
    assert control[0]['ref_sha256'] == control[1]['ref_sha256']
    assert control[1]['errors'] - control[0]['errors'] == historical['score_change']['cp_errors']
    results['archived_ami_mask_control_current_then_weight_upload'] = control
    hotspot = []
    for f in sorted((OUT/'dixtral-nsf-repetition-control').glob('*/result.json')):
        archived = read(f)
        d, = (ART/archived['attempt']).rglob('wer/sdm_MTG_32069_sc_plaza_0')
        r,h = saved_pair(d)
        score = cp(r,h)
        assert (score.errors, score.length) == (archived['cp_errors'], archived['cp_length'])
        hotspot.append(dict(run=archived['run'], archive=rel(f), ref_sha256=sha(d/'ref.json'),
                            errors=score.errors, length=score.length, insertions=score.insertions))
    results['archived_nsf_repetition_controls'] = hotspot
    write('asr-meetings.jsonl', meetings)
    write('asr-results.json', results)


if __name__ == '__main__':
    run()
