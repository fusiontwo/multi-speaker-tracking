"""Prepare and import independent WOLF utterance annotations, without playback.

Candidate review alone cannot establish completeness: every headset's entire
selected interval must be reviewed, including ASR omissions. No generated word
timestamps are carried into a human utterance-level reference.
"""
import argparse
import copy
import csv
import json
import math
from pathlib import Path
from .common import dump,sha


def readcsv(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))


def writecsv(path,rows,fields=None):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)


def prepare(source,out):
    source=Path(source).resolve();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'review_manifest.json').exists():raise ValueError('Fresh directory required to preserve reviewer edits')
    candidates=readcsv(source/'human_review.csv');manifest=json.loads((source/'manifest_candidates.json').read_text())
    sessions={r['id']:dict(duration=r['num_samples']/r['sample_rate'],headsets=[]) for r in manifest}
    rows=[];coverage=[]
    for i,r in enumerate(candidates):
        rows.append(dict(candidate_id=str(i),**r))
        if r['headset'] not in sessions[r['session']]['headsets']:
            sessions[r['session']]['headsets'].append(r['headset'])
            coverage.append(dict(session=r['session'],headset=r['headset'],start=0.,end=sessions[r['session']]['duration'],
                complete_interval_reviewed='',missed_utterances_added='',crosstalk_checked='',reviewer='',reviewed_at='',notes='',headset_audio=r['headset_audio'],array_audio=r['array_audio']))
    fields=['session','headset','verified_start','verified_end','verified_speaker','verified_text','reviewer','notes']
    writecsv(out/'candidate_review.csv',rows);writecsv(out/'coverage_review.csv',coverage);writecsv(out/'additional_segments.csv',[],fields)
    dump(out/'review_manifest.json',dict(source=str(source),source_manifest_sha256=sha(source/'manifest_candidates.json'),
        source_candidates_sha256=sha(source/'human_review.csv'),candidate_count=len(rows),sessions=sessions,
        candidate_ids=[r['candidate_id'] for r in rows],human_verified=False))
    instructions='''<!doctype html><html lang="ko"><meta charset="utf-8"><title>WOLF 독립 주석 검토 자료</title>
<style>body{font:17px/1.8 sans-serif;max-width:900px;margin:40px auto;padding:24px}table{border-collapse:collapse}td,th{border:1px solid #ddd;padding:12px}code{background:#eee;padding:3px}a{color:#14647b}</style>
<h1>WOLF 독립 주석 검토 자료</h1><p>이 자료는 자동 전사를 검토하기 위한 양식이다. 현재 사람의 확인이 이루어진 정답 자료는 없다. 파일을 여는 것만으로 소리가 재생되지 않는다.</p>
<table><tr><th>파일</th><th>작성 내용</th></tr>
<tr><td><a href="candidate_review.csv">기존 자동 전사 후보</a></td><td>모든 행에서 keep=yes/no, reviewer를 직접 작성한다. yes인 행에는 verified_text, verified_speaker, verified_start, verified_end를 채운다. 후보가 맞아도 빈 칸은 승인으로 처리하지 않는다. 중복·다른 헤드셋의 누설 발화는 제거하거나 올바른 화자로 수정한다.</td></tr>
<tr><td><a href="additional_segments.csv">누락 발화 추가</a></td><td>자동 전사에 없는 발화를 새 행으로 추가한다. 시간은 선택한 120초 구간의 시작이 0초다. 동일 발화를 여러 헤드셋에서 중복 추가하지 않는다.</td></tr>
<tr><td><a href="coverage_review.csv">전체 구간 검토</a></td><td>각 헤드셋의 전체 구간을 확인한 뒤 complete_interval_reviewed, missed_utterances_added, crosstalk_checked에 yes를 작성하고 reviewer와 reviewed_at을 기입한다. 자동 전사 후보 구간만 확인해서는 안 된다.</td></tr></table>
<p>CSV는 UTF-8이다. headset_audio와 array_audio에 기존 녹음의 절대 경로가 있다. 화자 ID는 같은 세션의 헤드셋 ID를 사용한다. 정체를 확인할 수 없는 화자나 경계가 남으면 검토 완료로 표시하지 않는다. 듣지 않고 자동으로 일괄 승인하지 않는다.</p>
<p>검토 후 <code>python -m aslbench.wolf_reference_review validate --review [이 폴더] --output [새 출력 폴더]</code>로 가져온다. 이 명령은 파일만 읽고 녹음·재생하지 않는다. 미작성·누락·중복 행과 잘못된 시간은 거부한다.</p>
<p>완성된 자료는 발화 단위 전사·화자·시간 주석이다. 자동 ASR의 단어 시간을 사람의 주석으로 복사하지 않는다. 단어 단위 시간 정답이 필요한 지표는 별도 주석이 필요하다. 검토자 기록과 원본 후보의 해시도 보존한다.</p></html>'''
    (out/'index.html').write_text(instructions)
    dump(out/'completion.json',dict(status='review_materials_prepared',sessions=len(sessions),candidates=len(rows),headset_intervals=len(coverage),human_reference_available=False,audio_playback=False))


def validate_records(meta,candidates,coverage,additional):
    errors=[];segments={s:[] for s in meta['sessions']}
    ids=[r.get('candidate_id','') for r in candidates]
    if len(ids)!=len(set(ids)) or set(ids)!=set(meta['candidate_ids']):errors.append('Candidate IDs are missing, duplicated, or changed')
    expected={(s,h) for s,v in meta['sessions'].items() for h in v['headsets']}
    actual=[(r.get('session'),r.get('headset')) for r in coverage]
    if len(actual)!=len(set(actual)) or set(actual)!=expected:errors.append('Every complete headset interval must be reviewed exactly once')
    def valid_time(r,a,b,duration):
        try:
            start=float(r[a]);end=float(r[b])
            if not (math.isfinite(start) and math.isfinite(end) and 0<=start<end<=duration):raise ValueError()
            return start,end
        except (ValueError,KeyError,TypeError):return None
    for r in coverage:
        session=meta['sessions'].get(r.get('session'))
        if session is None:continue
        interval=valid_time(r,'start','end',session['duration'])
        flags=['complete_interval_reviewed','missed_utterances_added','crosstalk_checked']
        if interval!=(0.,session['duration']) or any(r.get(k,'').strip().lower()!='yes' for k in flags) or not all(r.get(k,'').strip() for k in ['reviewer','reviewed_at']):
            errors.append(f"Unreviewed full interval: {r.get('session')}/{r.get('headset')}")
    for i,r in enumerate(candidates+additional):
        label='candidate '+r.get('candidate_id','') if i<len(candidates) else 'addition '+str(i-len(candidates))
        session=r.get('session');spec=meta['sessions'].get(session)
        if spec is None or r.get('headset') not in spec['headsets']:errors.append(label+': invalid source track');continue
        keep=r.get('keep','yes' if i>=len(candidates) else '').strip().lower()
        if keep not in ['yes','no'] or not r.get('reviewer','').strip():errors.append(label+': decision/reviewer missing');continue
        if keep=='no':continue
        interval=valid_time(r,'verified_start','verified_end',spec['duration'])
        if not interval or not r.get('verified_text','').strip() or r.get('verified_speaker') not in spec['headsets']:
            errors.append(label+': corrected text/speaker/timing missing or invalid');continue
        segments[session].append(dict(start=interval[0],end=interval[1],speaker=r['verified_speaker'],text=r['verified_text'].strip(),annotation_reviewer=r['reviewer'].strip()))
    for session,rows in segments.items():
        keys=[(r['start'],r['end'],r['speaker'],r['text']) for r in rows]
        if len(keys)!=len(set(keys)):errors.append(session+': duplicate retained utterance')
    return errors,segments


def validate(review,out):
    review=Path(review).resolve();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'validation.json').exists():raise ValueError('Fresh output required')
    meta=json.loads((review/'review_manifest.json').read_text());source=Path(meta['source'])
    candidates=readcsv(review/'candidate_review.csv');coverage=readcsv(review/'coverage_review.csv');additional=readcsv(review/'additional_segments.csv')
    errors,segments=validate_records(meta,candidates,coverage,additional)
    if sha(source/'manifest_candidates.json')!=meta['source_manifest_sha256'] or sha(source/'human_review.csv')!=meta['source_candidates_sha256']:
        errors.append('Original candidate files changed')
    original=readcsv(source/'human_review.csv')
    for r in candidates:
        try:o=original[int(r['candidate_id'])]
        except (KeyError,ValueError,IndexError):continue
        if any(r.get(k)!=o[k] for k in ['session','headset','segment','start','end','candidate_text']):errors.append('Immutable original candidate columns changed')
    dump(out/'validation.json',dict(complete=not errors,errors=errors,review=str(review),
        review_sha256={p.name:sha(p) for p in review.glob('*.csv')},word_timestamps_human_verified=False,
        caveat='Completeness checks enforce the annotation contract; they cannot independently establish the truth of reviewer declarations.'))
    if errors:return False
    manifest=copy.deepcopy(json.loads((source/'manifest_candidates.json').read_text()))
    for row in manifest:
        row['segments']=sorted(segments[row['id']],key=lambda s:(s['start'],s['speaker']))
        row['metadata'].update(human_verified=True,reference_status='Human-reviewed utterance text, speaker and boundaries; no human word timestamps',review_manifest=str(out/'validation.json'))
    dump(out/'manifest_reviewed.json',manifest)
    return True


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','validate']);p.add_argument('--source');p.add_argument('--review');p.add_argument('--output',required=True);a=p.parse_args()
    if a.mode=='prepare':prepare(a.source,a.output)
    elif not validate(a.review,a.output):raise SystemExit('Reference remains unverified; see validation.json')
