"""Bound exact utterance recognition when ASR provides segment times and ordered words."""
from baselines.patse.transcribe import tokens


def exact_status(segments, start, end, reference):
    """Classify exactness over every order-preserving assignment of boundary words.

    Interior segments contribute all words. A left/right boundary can cut a
    suffix/prefix, and a single segment spanning both allows a contiguous
    subsequence. The most recent segment may be empty after normalization.
    """
    if end<=start:
        raise ValueError('Empty utterance interval')
    used=[]
    previous_end=None
    for seg in segments:
        a,b=seg['start'],seg['end']
        if b<a or (previous_end is not None and a<previous_end):
            raise ValueError('Word bounds require chronological nonoverlapping ASR segments')
        previous_end=b
        words=tokens(seg['text'])
        if words and a<end and b>start:
            used.append((words,a<start,b>end))
    reference=list(reference)
    if len(used)==1 and used[0][1] and used[0][2]:
        words=used[0][0]
        can=any(words[i:i+len(reference)]==reference for i in range(len(words)-len(reference)+1))
        return 'uncertain' if can else 'impossible'
    offsets={0}
    flexible=False
    for words,left,right in used:
        if left and right:raise ValueError('Overlapping ASR spans')
        if left:
            options=[words[i:] for i in range(len(words)+1)]
        elif right:
            options=[words[:i] for i in range(len(words)+1)]
        else:
            options=[words]
        flexible |= left or right
        offsets={off+len(part) for off in offsets for part in options
                 if off+len(part)<=len(reference) and reference[off:off+len(part)]==part}
    if len(reference) not in offsets:return 'impossible'
    return 'uncertain' if flexible else 'certain'
