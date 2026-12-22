"""Earlier N01 and synthetic Weak Recall. References are loaded only at scoring."""
import v14.infer as infer
import v14.score as score
from v12.diagnostic import records,refs
from pathlib import Path
import sys
def references(job):
    for r in records(job):
        y,mask,ids,w=refs(job,r)
        score.weakframe=lambda *args:w
        yield dict(r,spk=ids),mask,y
if __name__=='__main__':
    for job in sys.argv[2:]:
        if sys.argv[1]=='infer':
            infer.records=records
            cache=Path('v9' if job=='n01' else 'v11')/'cache'
            from v12.dataset import read
            infer.read=lambda path:read(cache/path.name)
            infer.infer(job)
        else:
            score.references=references
            score.score(Path('v14/results'),job)
