"""Official MeetEval APIs with explicit normalization and timestamp requirements."""
import dataclasses
import re

def without_markup(text):
    # NOTSOFAR word timings include events such as <fill/> and <unknown/>.
    # Keep spoken fillers or names in ordinary words, including text between paired tags.
    return re.sub(r"</?[A-Za-z][A-Za-z0-9_:-]*\s*/?>", " ", text)


def meeting_word_errors(reference,hypothesis,tcp_collar=5.0,normalizer='lower,rm(.?!,)'):
    import meeteval
    # SegLST preserves recording and speaker identity; one record per word for tcpWER.
    required={'session_id','speaker','words','start_time','end_time'}
    for row in reference+hypothesis:
        if not required.issubset(row):raise ValueError('Missing word/timestamp identity')
        if row['start_time']>row['end_time']:raise ValueError('Invalid word timing')
    ref=meeteval.io.SegLST(reference);hyp=meeteval.io.SegLST(hypothesis)
    cp=meeteval.wer.cpwer(ref,hyp,normalizer=normalizer)
    tc=meeteval.wer.tcpwer(ref,hyp,collar=tcp_collar,normalizer=normalizer)
    return {'cpWER':{k:dataclasses.asdict(v) for k,v in cp.items()},'tcpWER':{k:dataclasses.asdict(v) for k,v in tc.items()},
        'tcp_collar_seconds':tcp_collar,'normalizer':normalizer,'backend':'meeteval'}
