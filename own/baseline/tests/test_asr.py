from evaluation.asr import meeting_word_errors

def test_official_meeteval_permutation():
 r=[dict(session_id='s',speaker='a',words='one',start_time=0.,end_time=1.),dict(session_id='s',speaker='b',words='two',start_time=1.,end_time=2.)]
 h=[dict(x,speaker={'a':'y','b':'x'}[x['speaker']]) for x in r]
 out=meeting_word_errors(r,h)
 assert out['cpWER']['s']['errors']==0 and out['tcpWER']['s']['errors']==0
