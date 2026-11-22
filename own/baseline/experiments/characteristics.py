import json
from pathlib import Path
from evaluation.io import read_jsonl,write_jsonl
from evaluation.records import ground_truth_records

def main():
    sessions=read_jsonl('results/manifests/sessions.jsonl');out=[]
    for s in sessions:
        out.extend(ground_truth_records(s))
    write_jsonl('results/failure_analysis/ground_truth_utterances.jsonl',out)
    print(json.dumps(dict(utterance_records=len(out),prediction_records=0,note='Annotation audit only; no model misses or recovery outcomes have been imputed.'),indent=2))
if __name__=='__main__':main()
