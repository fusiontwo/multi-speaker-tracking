import v12.acquire as a
from pathlib import Path
import soundfile as sf
f=Path('v12/uma/mic0.wav')
assert sf.info(f).frames==43624000
a.paths=lambda job:[('N08_A1',f)]
a.main('uma')
