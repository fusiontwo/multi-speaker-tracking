"""Repeat the original training-device split without concurrent writers."""
import json,sys
from pathlib import Path
import v9.pc as pc
ids=set(Path('v10/configs/pc_gpu_ids.txt').read_text().split())
assert len(ids)==35
device=sys.argv[1]
read=pc.rows
def select(job):
 return [r for r in read(job) if ((r['id'] in ids)==(device=='cuda'))]
pc.rows=select
if device=='cuda':
 import torch
 torch.cuda.set_per_process_memory_fraction(.10)
sys.argv=[sys.argv[0],device,'train']
pc.main()
