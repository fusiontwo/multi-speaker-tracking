"""Rescore all published units and two separately defined lexical sensitivities."""
from pathlib import Path
from collections import Counter, defaultdict
import hashlib,json,logging
import meeteval
logging.getLogger('meeteval').setLevel(logging.ERROR)
out=Path(__file__).resolve().parent
base=out.parents[2]
read=lambda p: json.loads(p.read_bytes())
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
def score(ref,hyp):
    obj,=meeteval.wer.cpwer(meeteval.io.SegLST(ref),meeteval.io.SegLST(hyp)).values()
    return {k:getattr(obj,k) for k in ('length','errors','substitutions','deletions','insertions')}
def longest_loop(words):
    best=None
    for period in range(1,min(40,len(words)//10)+1):
        matches=0
        for i in range(period,len(words)+1):
            if i<len(words) and words[i]==words[i-period]:
                matches+=1
                continue
            span=matches+period
            if matches and span>=10*period and (best is None or span>best['span']):
                start=i-span
                best=dict(start=start,span=span,period=period,full_cycles=span//period,phrase=' '.join(words[start:start+period]))
            matches=0
    return best
def run():
    totals=defaultdict(lambda:defaultdict(Counter))
    roster=[json.loads(l) for l in (out.parent/'asr-meetings.jsonl').read_text().splitlines()]
    results=[]
    for m in roster:
        ds=m['dataset']
        for c in m['cuts']:
            path=base/c['scored_files']; rf=path/'ref.json'; hf=path/'tcp_wer_hyp.json'
            assert sha(rf)==c['ref_sha256'] and sha(hf)==c['hyp_sha256']
            ref,hyp=read(rf),read(hf)
            official=score(ref,hyp)
            assert official==c['cp']
            marker=[]; loops=[]; sans_marker=[]; sans_loop=[]
            for s in hyp:
                w=s['words'].split()
                terminal=w[-1:]==['halucination']
                if terminal: marker.append(s['speaker'])
                assert 'halucination' not in w[:-1]
                sans_marker.append(dict(s,words=' '.join(w[:-1])) if terminal else s)
                witness=longest_loop(w)
                if witness:
                    loops.append(dict(speaker=s['speaker'],**witness))
                    i,n,k=witness['start'],witness['period'],witness['full_cycles']
                    sans_loop.append(dict(s,words=' '.join(w[:i+n]+w[i+n*k:])))
                else: sans_loop.append(s)
            scores=dict(official=official,remove_terminal_marker=score(ref,sans_marker) if marker else official,
                        keep_one_copy_of_longest_loop=score(ref,sans_loop) if loops else official)
            for key,value in scores.items(): totals[ds][key].update(value)
            totals[ds]['inventory'].update(units=1,targets=len(hyp),markers=len(marker),flagged_loops=len(loops),
                                         reference_marker_count=sum(x['words'].split().count('halucination') for x in ref))
            results.append(dict(dataset=ds,cut=c['cut'],scored_files=c['scored_files'],hyp_sha256=sha(hf),marker=marker,loops=loops,scores=scores))
    (out/'units.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in results))
    (out/'corpus.json').write_text(json.dumps(totals,indent=2)+'\n')
if __name__=='__main__':run()
