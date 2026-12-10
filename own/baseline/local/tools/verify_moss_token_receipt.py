"""Check the token observer against an earlier unmodified raw-audio greedy decode."""
import hashlib
import json
from pathlib import Path
import struct
import sys

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
sys.path.insert(0,str(base/'recipes'))
from moss import ReleaseDecoder

control = base/'evidence/inputs/moss-movies-prefix-current.json'
prior = json.loads(control.read_text())
wav = root/'data/moss-movies/validation'/prior['sample']
decoder = ReleaseDecoder('cuda')
result = decoder.transcribe(wav,96,'movies')
g = result['generation']
observed = g['observed']
assert result['input_sha256']==prior['audio_sha256'] and result['runtime']['checkpoint']==prior['checkpoint']
assert g['prompt_sha256']==prior['prompt_sha256'] and result['raw_text']==prior['text']
assert observed['prompt_ids_i64le_sha256']==prior['inputs']['input_ids']['sha256']
expected = b''.join(struct.pack('<q',token) for token in prior['generated_ids'])
assert observed['generated_ids_i64le_sha256']==hashlib.sha256(expected).hexdigest()
assert observed['final_token_ids']==prior['generated_ids'][-8:]
assert observed['generated_tokens']==observed['max_new_tokens']==prior['generated_tokens']==96
assert observed['last_token_id'] not in observed['eos_token_ids']
proof = dict(sample=prior['sample'],input_sha256=result['input_sha256'],runtime=result['runtime'],generation=g,
             original_receipt_sha256=hashlib.sha256(control.read_bytes()).hexdigest(),
             matching_generated_tokens=observed['generated_tokens'],
             raw_text_sha256=hashlib.sha256(result['raw_text'].encode()).hexdigest())
(base/'evidence/inputs/moss-token-receipt-pilot.json').write_text(json.dumps(proof,indent=2)+'\n')
print(observed['generated_ids_i64le_sha256'],observed['final_token_ids'],flush=True)
