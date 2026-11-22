"""Direct former parallel workflow entry points to the bounded registered queue."""
import subprocess
from pathlib import Path


def start():
    root=Path(__file__).resolve().parents[1]
    unit=root/'configs/systemd/multispeaker-baselines.service'
    subprocess.run(['systemctl','--user','enable','--now',str(unit)],check=True)
    print('Registered serial execution status:',root/'results/logs/serial_experiments/state.json')
