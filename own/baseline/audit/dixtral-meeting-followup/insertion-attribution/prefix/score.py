import difflib,json,sys
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
import raw_score as replay
from utils.evaluation import process_session
from lhotse import CutSet
import numpy as np
raw=json.loads((here/'raw.json').read_bytes())
raw['all_token_ids']=raw['prompt_ids']+raw['new_ids']
cut,=CutSet.from_file(here.parent/'plaza.jsonl.gz')
h,=process_session(np.array(raw['all_token_ids']),replay.tok,raw['speaker'],cut)
raw['release']=h['text']
r=replay.summarize('plaza',[raw],partial=True)
ref,arc=replay.archive('plaza')
a=next(s['words'].split() for s in arc if s['speaker']=='Beth')
n=replay.norm(raw['raw']).split()
match=difflib.SequenceMatcher(None,n,a,autojunk=False).find_longest_match()
unit=next(json.loads(l) for l in (here.parent/'units.jsonl').read_text().splitlines() if cut.id in l)
loop=unit['loops'][0]
phrase=loop['phrase'].split()
def cycle_span(words,pattern):
    best=dict(start=0,phase=0,length=0)
    for pos in range(len(words)):
        for phase in range(len(pattern)):
            i=0
            while pos+i<len(words) and words[pos+i]==pattern[(phase+i)%len(pattern)]:
                i+=1
            if i>best['length']:best=dict(start=pos,phase=phase,length=i)
    return best
def direct_repeat(seq):
    best=None
    for period in range(1,min(40,len(seq)//3)+1):
        for i in range(len(seq)-3*period+1):
            length=period
            while i+length<len(seq) and seq[i+length]==seq[i+length-period]:
                length+=1
            if length>=3*period and (best is None or length>best['span']):
                best=dict(start=i,period=period,span=length,full_copies=length//period,pattern=seq[i:i+period])
    return best
def repeated_substring(seq):
    best=dict(length=0)
    for i in range(len(seq)):
        for j in range(i+1,len(seq)):
            length=0
            while length<j-i and j+length<len(seq) and seq[i+length]==seq[j+length]:
                length+=1
            if length>best['length']:
                best=dict(length=length,first=i,second=j,pattern=seq[i:i+length])
    return best
r['longest_non_overlapping_exact_repeat']={k:repeated_substring(seq) for k,seq in
        [('raw_token_ids',raw['new_ids']),('normalized_words',n)]}
cycle=cycle_span(n,phrase)
r['exact_tandem_at_least_three_copies']={k:direct_repeat(seq) for k,seq in
        [('raw_token_ids',raw['new_ids']),('raw_surface_words',raw['raw'].lower().split()),('normalized_words',n)]}
anchor='around the grapevine and that someone would not come and speak to you'.split()
reference_words=' '.join(s['words'] for s in sorted(ref,key=lambda x:x['start_time']) if s['speaker']=='Beth').split()
r['repeated_phrase_reference_check']={'phrase':' '.join(anchor),'counts':{
    label:sum(words[i:i+len(anchor)]==anchor for i in range(len(words))) for label,words in
    [('raw_normalized',n),('beth_full_reference',reference_words),('archive_hypothesis',a)]}}
r.update(official_archive_loop=loop['phrase'],matched_cyclic_words=cycle,normalized_text=' '.join(n),
         raw_continuation=raw['raw'],release_text=h['text'],longest_contiguous_archive_match=dict(prefix_offset=match.a,archive_offset=match.b,words=match.size),
         sampled_tokens=len(raw['new_ids']),returned_normally=(here/'returned.json').is_file())
(here/'scores.json').write_text(json.dumps(r,indent=2)+'\n')
print('Captured tokens',len(raw['new_ids']),'longest cyclic match',cycle)
