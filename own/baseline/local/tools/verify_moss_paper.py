"""Extract the two MOSS evaluation instructions verbatim from the versioned LaTeX."""
import ast
import hashlib
import json
from pathlib import Path
import re
import tarfile
from urllib.request import urlopen

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
source='https://arxiv.org/src/2601.01554v7'
archive=root/'docs/moss-v7-source.tar.gz'
if not archive.exists():
    with urlopen(source,timeout=60) as response:
        archive.write_bytes(response.read())
with tarfile.open(archive) as tar:
    tex=tar.extractfile('paper.tex').read()
lines=tex.decode().splitlines()
instructions=[s.strip() for s in lines if s.startswith(('请将音频转写为文本，每一段','请将以下对话转录为文本，使用 [S1] [S2]'))]
assert len(instructions)==2
default_script=root/'src/moss/moss_transcribe_diarize/inference_utils.py'
nodes=ast.parse(default_script.read_text()).body
defaults=[ast.literal_eval(n.value) for n in nodes if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='DEFAULT_PROMPT' for t in n.targets)]
assert defaults==instructions[:1]
assert all(re.search(r'[\u4e00-\u9fff]',s) for s in instructions)
report=dict(source=source,archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),paper_tex_sha256=hashlib.sha256(tex).hexdigest(),
            reference='Appendix A.1, MOSS Transcribe Diarize Prompts',stock_matches_aishell_and_podcast=True,
            prompts=dict(timestamps=instructions[0],movies=instructions[1]))
dest=base/'locks/moss-paper-prompts.json'
if dest.is_file():assert json.loads(dest.read_text())==report
else:dest.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
print({k:v for k,v in report.items() if k!='prompts'})
