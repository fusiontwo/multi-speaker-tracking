"""Verify the vLLM source used by the deployment command in the pinned OpenMOSS release."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import subprocess
from urllib.request import Request, urlopen

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
revision = '68b4a1d582818e67adc903bf1b8fc5a5447da2fa'
model_source = 'vllm/model_executor/models/moss_transcribe_diarize.py'
paths = [model_source, 'vllm/entrypoints/speech_to_text/base/serving.py',
         'vllm/entrypoints/speech_to_text/base/protocol.py', 'vllm/entrypoints/speech_to_text/base/utils.py',
         'vllm/entrypoints/speech_to_text/transcription/api_router.py', 'vllm/config/speech_to_text.py',
         'vllm/multimodal/processing/context.py', 'vllm/multimodal/media/audio.py',
         'vllm/multimodal/audio.py', 'vllm/exceptions.py', 'vllm/envs.py']
destination = root/'docs/moss-vllm-pinned'


def fetch(url):
    with urlopen(Request(url,headers={'User-Agent':'official-speech-reproduction'}),timeout=30) as response:
        return response.read()


def main():
    repo = root/'src/moss'
    commit = subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
    readme = subprocess.check_output(['git','-C',str(repo),'show',commit+':README.md'])
    assert readme == (repo/'README.md').read_bytes()
    assert f'https://wheels.vllm.ai/{revision}/cu129'.encode() in readme
    tree_url = f'https://api.github.com/repos/vllm-project/vllm/git/trees/{revision}?recursive=1'
    tree = json.loads(fetch(tree_url))
    assert not tree['truncated']
    blobs = {row['path']:row for row in tree['tree'] if row['type']=='blob'}

    def verify(path):
        blob = blobs[path]
        url = f'https://raw.githubusercontent.com/vllm-project/vllm/{revision}/{path}'
        local = destination/path
        data = local.read_bytes() if local.exists() else fetch(url)
        git_sha = hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
        assert git_sha == blob['sha'] and len(data)==blob['size']
        local.parent.mkdir(exist_ok=True,parents=True)
        if not local.exists():
            tmp = local.with_suffix('.pending')
            tmp.write_bytes(data)
            tmp.replace(local)
        return (path,dict(url=url, git_blob=git_sha, sha256=hashlib.sha256(data).hexdigest(), bytes=len(data)))

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        records = dict(pool.map(verify,paths))
    receipt = dict(openmoss_commit=commit,openmoss_readme_sha256=hashlib.sha256(readme).hexdigest(),
                   vllm_commit=revision,tree_url=tree_url,git_tree=tree['sha'],files=records)
    out = base/'locks/moss-vllm-sources.json'
    if out.exists():
        previous=json.loads(out.read_bytes())
        assert {k:v for k,v in previous.items() if k!='files'} == {k:v for k,v in receipt.items() if k!='files'}
        assert all(records[k]==v for k,v in previous['files'].items())
    tmp=out.with_suffix('.pending')
    tmp.write_text(json.dumps(receipt,indent=2)+'\n')
    tmp.replace(out)
    print(len(records),revision,flush=True)


if __name__=='__main__':
    main()
