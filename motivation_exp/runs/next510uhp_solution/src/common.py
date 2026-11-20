"""Shared paths and non-destructive hardware guard."""
from pathlib import Path
import contextlib,fcntl,hashlib,json,sys,time,re,subprocess
R=Path(__file__).resolve().parents[1]
PROJECT=R.parents[1]
PREVIOUS=PROJECT/'runs/longform_10speaker_array'
sys.path.insert(0,str(PREVIOUS/'src'))
import hardware_validation as legacy
discover=legacy.discover

def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2))

def wait_until(deadline,cancel=None):
    while True:
        if cancel is not None and cancel.is_set():raise RuntimeError('Playback cancelled; reference is not completed')
        left=deadline-time.monotonic()
        if left<=0:return
        if left>.001:time.sleep(min(left-.0004,.05))

@contextlib.contextmanager
def audio_guard(quiet_max_percent=25):
    # Coordinates our experiments and refuses to interrupt any existing PCM.
    with (R/'experiments/audio.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        busy=[]
        for p in Path('/proc/asound').glob('card*/pcm*/sub*/status'):
            s=p.read_text()
            if not s.startswith('closed') and 'state: SUSPENDED' not in s:busy.append(str(p))
        if busy:raise RuntimeError('Existing audio job is active; will not stop it: '+str(busy))
        # The user's quiet-office request persists. Refuse unexpected loud
        # device settings instead of silently replaying at an old 100% level.
        for d in discover():
            card=d['properties']['alsa.card']
            s=subprocess.check_output(['amixer','-c',card,'sget','PCM'],text=True)
            values=[int(x) for x in re.findall(r'\[(\d+)%\]',s)]
            if not values or max(values)>quiet_max_percent:
                raise RuntimeError(f'Speaker card {card} exceeds the quiet {quiet_max_percent}% limit; no audio started')
        try:yield
        finally:fcntl.flock(lock,fcntl.LOCK_UN)

def record(label,seconds,callback):
    legacy.hw.ROOT=R
    return legacy.hw.record(label,seconds,callback)
