"""Clocked replay from N01; acoustic and spatial backbones on GPU, other operations on CPU."""
from v11.live import *
from inference.stream import Streaming
from v9.live import check
from inference.arrays import array
torch.set_num_threads(2)
assert torch.cuda.mem_get_info()[0]>8000*2**20
torch.cuda.set_per_process_memory_fraction(.30)
n=Nemotron('0.32','cuda');p=PhaseCoder().cuda()
bench.RAW=Path('v11/results')
for tag in sys.argv[1:]:
 if tag=='baseline':e=Streaming(n,p,UMA,'nemo');test={}
 else:
  cls=Adaptive if tag=='v11' else Stream
  version='v9' if tag=='v11' else tag
  test=check(cls(n,p,array(8),version))
  e=cls(n,p,UMA,version)
 for _ in range(33):e.push(np.zeros((160,16),'f'))
 torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
 label='gpu_'+tag
 result=bench.paced(e,steps=180,label=label)
 result.update(device=torch.cuda.get_device_name(),allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),tests=test)
 print(result,flush=True)
 (bench.RAW/('paced_'+label+'.json')).write_text(json.dumps(result,indent=2))
