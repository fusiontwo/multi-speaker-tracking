from shared import *
import platform,subprocess,datetime,shutil
from importlib.metadata import version
def command(args):
    proc=subprocess.run(args,cwd=ROOT,capture_output=True,text=True);return dict(code=proc.returncode,output=proc.stdout.strip(),stderr=proc.stderr.strip())
def run():
    disk=shutil.disk_usage(HERE)
    receipt=dict(recorded=datetime.datetime.now().astimezone().isoformat(),root=str(ROOT),commit=command(['git','rev-parse','HEAD']),local_proposal_changes=command(['git','status','--short','--','.']),boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),kernel=platform.release(),processor=command(['lscpu','-J']),packages={k:version(k) for k in ['pandas','scipy','numpy','matplotlib','pillow']},disk_available_bytes=disk.free,free=command(['free','-b']),gpu=command(['nvidia-smi','--query-gpu=name,memory.total,memory.used','--format=csv,noheader']),jobs='New waveform and language models were run on CPU. Local Qwen used 3 pinned cores, one model. Real waveform census and MIRD used 1 core. DiariZen used 2 pinned logical CPUs per job. Concurrent detector workers used 170% CPU quotas, Nice 10 and 6,500M memory caps. The paired pipeline worker used a 7,800M memory cap. All three had MemorySwapMax=0. Recording and result locks prevented duplicate native census work. Included-service Astra serial; no paid API fallback.')
    writej(RES/'environment.json',receipt)
if __name__=='__main__':run()
