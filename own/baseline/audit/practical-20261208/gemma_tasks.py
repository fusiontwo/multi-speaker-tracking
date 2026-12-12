"""Validate task prompts, spatial/audio slots and supervised answer offsets for the saved optimizer's curriculum."""
import json
from pathlib import Path
import sys

from transformers import AutoTokenizer

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'final-20261206'))
import gemma


def main():
    tok = AutoTokenizer.from_pretrained(gemma.actual.SNAP,local_files_only=True)
    ids = dict(sot=tok.convert_tokens_to_ids('<start_of_turn>'),eot=tok.convert_tokens_to_ids('<end_of_turn>'),
               bsa=tok.convert_tokens_to_ids('<unused0>'),esa=tok.convert_tokens_to_ids('<unused1>'),bos=tok.bos_token_id)
    train = gemma.M.Store('train')
    gemma.repair_training_questions(train)
    gemma.complete_training_pools(train)
    stages = gemma.sampler(train)
    first = {}
    for stage in stages:
        for sid,qi in stage:
            q = train.scenes[sid]['qa'][qi]
            first.setdefault(q['task'], (sid,qi))
        if len(first)==4:
            break
    report = {}
    for task,(sid,qi) in sorted(first.items()):
        q = train.scenes[sid]['qa'][qi]
        prompt,answer = gemma.G.encode_example(tok,ids,gemma.data.C.PROMPTS[task]['system'],q['user'],q['answer'])
        spatial = [i for i,t in enumerate(prompt) if t==gemma.G.SPATIAL_PH]
        audio = [i for i,t in enumerate(prompt) if t==262273]
        assert len(spatial)==len(audio)==gemma.data.C.N_SPATIAL==188
        assert spatial==list(range(spatial[0],spatial[0]+188)) and audio==list(range(audio[0],audio[0]+188))
        assert spatial[-1] < audio[0] and prompt[spatial[0]-1]==ids['bsa'] and prompt[spatial[-1]+1]==ids['esa']
        assert tok.decode(answer[:-1])==q['answer'] and answer[-1]==ids['eot']
        positions=range(len(prompt)-1,len(prompt)+len(answer)-1)
        combined=prompt+answer
        assert [combined[i+1] for i in positions]==answer
        paired = {}
        for style in ('tasks-dry-2000','tasks-2000'):
            rows=[json.loads(p.read_text()) for p in sorted((gemma.OUT/style).glob(task+'-*.json'))]
            paired[style]=dict(n=len(rows),teacher_prefers_both=sum(x['teacher_correct'] for x in rows),
                free_prefers_both=sum(x['free_pair']['strictly_prefers_own_on_both'] for x in rows),
                decoded_to_eot=sum(y['ended'] for x in rows for y in x['generated']),
                generation_count=sum(len(x['generated']) for x in rows))
        report[task]=dict(first_scene=sid,question_index=qi,prompt_tokens=len(prompt),
            spatial_start=spatial[0],audio_start=audio[0],answer_tokens_with_eot=len(answer),saved_pairs=paired)
    assert len(report)==4
    (here/'gemma-tasks.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
