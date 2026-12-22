"""Accelerate the training suffix, keeping a multi-meeting buffer to CPU shards."""
import torch,sys
import v9.pc as pc
assert torch.cuda.mem_get_info()[0]>8*2**30
torch.cuda.set_per_process_memory_fraction(.10)
rows=pc.rows('train')
def reverse(job):
 for i in range(len(rows)-1,7,-1):
  if i<40 or any((pc.base/'cache'/('train_'+r['id']+'_pc.npz')).exists() for r in rows[i-12:i]):return
  yield rows[i]
pc.rows=reverse
sys.argv=[sys.argv[0],'cuda','train']
pc.main()
