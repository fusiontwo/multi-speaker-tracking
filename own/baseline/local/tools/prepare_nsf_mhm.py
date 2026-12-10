"""Mix synchronized original NOTSOFAR headsets once per meeting and attest both official session IDs."""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import numpy as np
import soundfile as sf
root=(Path(__file__).resolve().parents[1]/'.artifacts').resolve()
data=root/'data'
out=data/'nemotron-eval'
close=data/'nsf-close/benchmark-datasets/eval_set/240629.1_eval_small_with_GT/MTG'
orig=data/'nsf-audio/benchmark-datasets/eval_set/240629.1_eval_small_with_GT/MTG'
audio_dir=data/'nsf-close/mixed'
audio_dir.mkdir(exist_ok=True)
rows=[r for r in json.loads((out/'manifest.json').read_text()) if r['condition']=='nsf-sc']
seen={}
for row in rows:
    uid=row['session']
    meeting='MTG_'+uid[1:6]
    if meeting not in seen:
        metadata=json.loads((orig/meeting/'gt_meeting_metadata.json').read_text())
        ids=sorted(metadata['ParticipantAliasToCtDevice'].values())
        paths=[close/meeting/'close_talk'/(mic+'.wav') for mic in ids]
        assert len(paths)==len(set(ids))
        audio=audio_dir/(meeting+'.flac')
        with ExitStack() as stack:
            files=[stack.enter_context(sf.SoundFile(p)) for p in paths]
            assert len({f.frames for f in files})==1,(meeting,[f.frames for f in files])
            assert all(f.samplerate==16000 and f.channels==1 for f in files)
            with sf.SoundFile(audio,mode='w',samplerate=16000,channels=1,subtype='PCM_24') as dst:
                for blocks in zip(*(f.blocks(blocksize=65536,dtype='float32') for f in files)):
                    dst.write(np.mean(blocks,axis=0))
            seen[meeting]=dict(file=str(audio),frames=files[0].frames,sha256=hashlib.sha256(audio.read_bytes()).hexdigest(),headsets=ids)
    row.update(condition='nsf-mhm',**seen[meeting])
assert len(rows)==160 and len(seen)==80
(out/'mhm.json').write_text(json.dumps(rows,indent=2)+'\n')
print(len(seen),'headset mixes;',len(rows),'sessions')
