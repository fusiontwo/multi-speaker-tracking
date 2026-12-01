"""Score-independent check: which AMI reference definition reproduces the LS-EEND paper's Table II
(speakers per meeting, overlap ratio). No model output is read.

Candidates:
  only_words            BUT AMI-diarization-setup only_words RTTMs (what our run used)
  word_and_vocalsounds  BUT AMI-diarization-setup word_and_vocalsounds RTTMs
  segments_xml          AMI manual annotations 1.6.2 segments/*.segments.xml (transcriber_start/end,
                        the segment-level timing used e.g. by Kaldi AMI ASR recipes), unioned per speaker
Overlap ratio = time with >=2 active speakers / time with >=1 active speaker, at 1 ms.
Usage: python -I refstats.py OUT.json
"""
import json, sys, zipfile, re
from pathlib import Path
import numpy as np

AMI = Path('/home/yereum/speech-official-XyMSS1/src/ami')
ZIP = Path('/home/yereum/speech-official-XyMSS1/docs/ami-anno.zip')
PAPER = {'train': (136, '3-5', 13.4), 'dev': (18, '4', 14.1), 'test': (16, '3-4', 14.6)}


def rttm_intervals(path):
    out = {}
    for line in path.read_text().splitlines():
        f = line.split()
        s = float(f[3]); d = float(f[4])
        out.setdefault(f[7], []).append((s, s + d))
    return out


def xml_intervals(z, meeting, agents):
    out = {}
    for name in z.namelist():
        m = re.fullmatch(r'segments/%s\.([A-Z])\.segments\.xml' % meeting, name)
        if not m:
            continue
        spk = agents.get(m.group(1), 'UNMAPPED_' + m.group(1))   # agent absent from meetings.xml (kept, reported)
        text = z.read(name).decode('latin-1')
        for seg in re.finditer(r'<segment\b[^>]*>', text):
            tag = seg.group(0)
            a = re.search(r'transcriber_start="([^"]+)"', tag) or re.search(r'starttime="([^"]+)"', tag)
            b = re.search(r'transcriber_end="([^"]+)"', tag) or re.search(r'endtime="([^"]+)"', tag)
            if a and b and float(b.group(1)) > float(a.group(1)):
                out.setdefault(spk, []).append((float(a.group(1)), float(b.group(1))))
    return out


def stats(intervals):
    end = max(e for v in intervals.values() for _, e in v)
    n = int(np.ceil(end * 1000)) + 2
    count = np.zeros(n, np.int16)
    for spk, v in intervals.items():
        act = np.zeros(n, bool)
        for s, e in v:
            act[int(round(s * 1000)):int(round(e * 1000))] = True   # union per speaker
        count += act
    return dict(speakers=len(intervals), speech_ms=int((count >= 1).sum()), overlap_ms=int((count >= 2).sum()),
                speaker_time_ms=int(count.sum()))


def main():
    z = zipfile.ZipFile(ZIP)
    meetings_xml = z.read('corpusResources/meetings.xml').decode('latin-1')
    agents = {}
    for m in re.finditer(r'<meeting\b[^>]*observation="([^"]+)"[^>]*>(.*?)</meeting>', meetings_xml, re.S):
        agents[m.group(1)] = {}
        for tag in re.findall(r'<speaker\b[^>]*>', m.group(2)):   # attribute order varies between meetings
            a = re.search(r'nxt_agent="([A-Z])"', tag); g = re.search(r'global_name="([^"]+)"', tag)
            agents[m.group(1)][a.group(1)] = g.group(1)
    result = {'annotation_zip_sha256': __import__('hashlib').sha256(ZIP.read_bytes()).hexdigest(),
              'ami_setup_commit': '2509d8933721023fab4def2618aabd5c28eb82e9', 'splits': {}}
    for split, (n_meet, spk_range, paper_ov) in PAPER.items():
        meetings = (AMI / 'lists' / f'{split}.meetings.txt').read_text().split()
        assert len(meetings) == n_meet
        row = {'paper': {'meetings': n_meet, 'speakers': spk_range, 'overlap_percent': paper_ov}, 'candidates': {}}
        for cand in ('only_words', 'word_and_vocalsounds', 'segments_xml'):
            tot = dict(speech_ms=0, overlap_ms=0, speaker_time_ms=0); spks = []
            for mt in meetings:
                if cand == 'segments_xml':
                    iv = xml_intervals(z, mt, agents[mt])
                else:
                    iv = rttm_intervals(AMI / cand / 'rttms' / split / f'{mt}.rttm')
                unmapped = sum(len(v) for k, v in iv.items() if k.startswith('UNMAPPED_'))
                if unmapped: row.setdefault('unmapped_xml_segments', {})[mt] = unmapped
                s = stats(iv); spks.append(s['speakers'])
                for k in tot: tot[k] += s[k]
            ov = 100 * tot['overlap_ms'] / tot['speech_ms']
            row['candidates'][cand] = dict(tot, overlap_percent=ov, overlap_rounded=round(ov, 1),
                                           matches_paper_overlap=round(ov, 1) == paper_ov,
                                           speakers_min_max=[min(spks), max(spks)])
            print(split, cand, f'{ov:.3f}', [min(spks), max(spks)], 'paper', paper_ov, flush=True)
        result['splits'][split] = row
    Path(sys.argv[1]).write_text(json.dumps(result, indent=1) + '\n')


if __name__ == '__main__':
    main()
