"""Trace original scored decodes through the collaborator's non-streaming HTTP formatter and evaluator."""
import argparse
import ast
from collections import Counter
from collections.abc import Mapping
import hashlib
import json
from pathlib import Path
import sys

from sglang_omni.models.moss_transcribe_diarize.config import MossTranscribeDiarizePipelineConfig
from sglang_omni.serve import speech_to_text
from sglang_omni.serve.transcription_chunking import needs_chunking
from sglang_omni.serve.transcriptions import TRANSCRIPTIONS_ENDPOINT, TRANSCRIPTION_RESPONSE_FORMATS

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
inputs = base/'evidence/inputs'
ci = root/'docs/sglang-moss-ci'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def text_sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def release():
    lock=read(inputs/'moss-serving-ci-sources.json')
    tree_file=ci/'sgl-project-sglang-omni-paths.json'
    assert sha(tree_file)==lock['manifest_sha256']
    tree=read(tree_file)
    assert tree['sha']==lock['revision'] and not tree['truncated']
    blobs={r['path']:r['sha'] for r in tree['tree'] if r['type']=='blob'}
    source=root/'src'/('sglang-omni-'+lock['revision'][:12])
    names=['sglang_omni/serve/speech_to_text.py','sglang_omni/serve/transcriptions.py',
           'sglang_omni/serve/transcription_chunking.py','sglang_omni/serve/transcription_adapters/moss_transcribe_diarize.py',
           'sglang_omni/models/moss_transcribe_diarize/config.py','sglang_omni/config/schema.py',
           'benchmarks/tasks/transcribe_diarize.py','benchmarks/eval/benchmark_asr_transcribe_diarize.py']
    for name in names:
        path=(ci if name.startswith('benchmarks/') else source)/name
        raw=path.read_bytes()
        assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==blobs[name]
    assert Path(speech_to_text.__file__).resolve()==source/names[0]
    # The benchmark checkout stores the original task module without its performance-runner dependencies.
    path=ci/names[-2]
    functions=[node for node in ast.parse(path.read_bytes()).body if isinstance(node,ast.FunctionDef)
               and node.name in ('extract_prediction_text','_segment_text')]
    assert len(functions)==2
    scope={'Mapping':Mapping,'JSONValue':object}
    exec(compile(ast.Module(body=functions,type_ignores=[]),str(path),'exec'),scope)
    return lock['revision'],{name:blobs[name] for name in names},scope['extract_prediction_text']


def compare_response(raw, audio, config, extractor):
    duration=speech_to_text.probe_audio_duration(audio)
    assert duration>0
    chunked=needs_chunking(duration,config.resolved_audio_chunking)
    assert not chunked
    reply=speech_to_text.assemble_speech_to_text_response(text=raw,response_format='verbose_json',
        endpoint_path=TRANSCRIPTIONS_ENDPOINT,task='transcribe',language=None,audio_bytes=audio,
        architectures=[config.architecture],duration_s=duration,response_formats=TRANSCRIPTION_RESPONSE_FORMATS)
    assert reply.status_code==200
    obj=json.loads(reply.body)
    result=extractor(obj)
    adapter=speech_to_text.resolve_speech_to_text_adapter([config.architecture])
    parsed=adapter.parse_segments(adapter.postprocess_text(raw))
    return result, obj, parsed, duration


def main(pilot):
    revision, blobs, extract=release()
    config=MossTranscribeDiarizePipelineConfig(model_path=str(root/'models/moss'))
    # Explicitly exercise the evaluator's alternate branch when a server omits full text.
    assert extract({'text':' full ', 'segments':[{'text':'different'}]})=='full'
    assert extract({'text':' ', 'segments':[{'text':' one '},{'text':'two'}]})=='one two'
    assert extract({'text':'','segments':[]})==''
    results={}
    for cohort,folder,roster in [('movies','moss-movies-paper','moss-movies'),('podcast','moss-google','moss-google')]:
        work=root/'outputs'/folder
        score=read(work/'score.json')
        items=score['inputs']
        assert len(items)==len({r['sample'] for r in items})=={'movies':800,'podcast':25}[cohort]
        chosen=([items[i] for i in ([0,1,145] if cohort=='movies' else [10,11])] if pilot else items)
        counts=Counter()
        records={}
        for item in chosen:
            uid=item['sample']
            audio=root/'data'/roster/'validation'/uid
            data=audio.read_bytes()
            assert hashlib.sha256(data).hexdigest()==item['audio_sha256']
            pred=work/item['prediction']
            assert sha(pred)==item['prediction_sha256']
            prediction=read(pred)
            raw=prediction['raw_text']
            assert prediction['input_sha256']==item['audio_sha256']
            text,response,parsed,seconds=compare_response(raw,data,config,extract)
            segments=response['segments']
            after=[(r['start'],r['end'],r['text'].strip()) for r in segments]
            before=[(r.start,r.end,r.text.strip()) for r in parsed]
            edits=0 if not before else sum(b[:2]!=a[:2] for b,a in zip(before,after,strict=True))
            speaker_turns=[(s['start'],s['end'],f"[{s['speaker']}]"+s['text']) for s in prediction['segments']]
            record=dict(raw_sha256=item['prediction_sha256'],audio_sha256=item['audio_sha256'],
                        seconds=seconds,direct_text_sha256=text_sha(raw),extracted_text_sha256=text_sha(text),
                        complete_text_equal=raw==text,parsed_segments=len(parsed),emitted_segments=len(segments),
                        local_parsed_segments=len(speaker_turns),parsed_sequences_equal=before==speaker_turns,
                        used_segment_fallback=not parsed and bool(segments),clamped_endpoints_or_starts=edits)
            counts.update(items=1,complete_text_equal=int(raw==text),empty_raw=int(not raw),parsed_segments=len(parsed),
                          emitted_segments=len(segments),fallback_recordings=int(record['used_segment_fallback']),
                          parsed_sequences_equal=int(record['parsed_sequences_equal']),clamped_segment_times=edits)
            records[uid]=record
        results[cohort]=dict(source_score_sha256=sha(work/'score.json'),totals=dict(counts),rows=records)
        print(cohort,dict(counts),flush=True)
    target=inputs/('moss-http-response-'+('pilot' if pilot else 'full')+'.json')
    report=dict(revision=revision,blobs=blobs,python=sys.executable,
                allow_audio_chunking=config.resolved_audio_chunking.allow_audio_chunking,cohorts=results,
                scope='Postprocessing and benchmark extraction on frozen original full-clip decodes. No new inference.')
    if target.is_file():
        assert read(target)==report
    else:
        tmp=target.with_suffix('.pending')
        tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        tmp.replace(target)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--pilot',action='store_true')
    main(parser.parse_args().pilot)
