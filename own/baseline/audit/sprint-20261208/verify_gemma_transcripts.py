"""Independently recount chronological T3 and requested T4 words from saved generated text."""
import json
from pathlib import Path
import sys

from rapidfuzz.distance import Levenshtein

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/'recipes/phasecoder_llm_20261202'))
import pllm_common as common
import pllm_score as score_a
import pllm_score_independent as score_b


def main(summary):
    stages = json.loads(summary.read_bytes())['development_pairs']
    for folder, tasks in stages.items():
        for task in ('T3', 'T4'):
            errors = words = replies = 0
            for path in sorted((HERE.parent/'final-20261206/gemma'/folder).glob(task+'-*.json')):
                row = json.loads(path.read_bytes())
                for reply, target in zip(row['generated'], row['reference'], strict=True):
                    if task == 'T3':
                        ref, hyp = score_b.scan(target), score_b.scan(reply['text'])
                        pairs = [(ref['transcript', i], hyp.get(('transcript', i))) for i in (1, 2)]
                    else:
                        pairs = [(score_a.t4_hyp(target), score_a.t4_hyp(reply['text']))]
                    for ref_text, hyp_text in pairs:
                        r = common.norm_text(ref_text).split()
                        h = common.norm_text(hyp_text).split() if isinstance(hyp_text, str) else []
                        errors += Levenshtein.distance(r, h)
                        words += len(r)
                    replies += 1
            saved = tasks[task]['transcription']
            assert replies == tasks[task]['replies'] and (errors, words) == (saved['word_errors'], saved['reference_words'])
            print(folder, task, errors, words)


if __name__ == '__main__':
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE/'gemma-development.json')
