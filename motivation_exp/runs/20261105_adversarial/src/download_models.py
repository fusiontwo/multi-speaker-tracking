from pathlib import Path
from huggingface_hub import snapshot_download
R=Path(__file__).resolve().parents[1]
for name in ['BUT-FIT/DiCoW_v3_3_large','Qwen/Qwen3-4B']:
 print('START',name,flush=True)
 print(snapshot_download(name,local_dir=R/'data/models'/name.split('/')[-1],allow_patterns=['*.py','*.json','*.safetensors','*.txt','*.model','README.md'],max_workers=2),flush=True)
