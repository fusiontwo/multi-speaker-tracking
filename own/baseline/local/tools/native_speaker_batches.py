"""Preserve the TS-ASR evaluation dataset's cut order and two-speaker minibatches."""


def cut_speakers(cut):
    tracks = [track['cut'] for track in cut['tracks']] if cut['type']=='MixedCut' else [cut]
    speakers = sorted({s['speaker'] for track in tracks for s in track.get('supervisions',[])})
    if not speakers:
        raise ValueError(f"No evaluation speakers in {cut['id']}")
    return speakers


def native_batches(cuts, maximum_cuts):
    groups = []
    start = examples = 0
    for stop,cut in enumerate(cuts,1):
        examples += len(cut_speakers(cut))
        if stop-start>=maximum_cuts and examples%2==0:
            groups.append((start,stop))
            start = stop
    if start<len(cuts):
        groups.append((start,len(cuts)))
    return groups


def speaker_pairs(cuts):
    rows = [(cut['id'],speaker) for cut in cuts for speaker in cut_speakers(cut)]
    return [tuple(rows[i:i+2]) for i in range(0,len(rows),2)]
