"""Read live B resource decisions plus the completed fixed-4 comparison."""
import json
from pathlib import Path

def ready():
    root=Path(__file__).resolve().parents[4]
    fixed=root/'audit/spatex-full-pair-training/direction/corrected/status.json'
    if json.loads(fixed.read_bytes())['phase'] not in ('complete','incomplete'):
        return False
    folder=root/'.artifacts/outputs/dicow-nsf-b-token-recovery'
    if (folder/'completed.json').exists() or (root/'audit/completion-20261203/dicow/nsf-complete.json').is_file():
        return True
    journal=folder/'events.jsonl'
    if not journal.exists():
        return False
    events=journal.read_text().splitlines()
    if not events or json.loads(events[-1])['status']!='resource_interruption':
        return False
    kib=int(next(s for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:')).split()[1])
    return 14*1024**2 <= kib <= 16*1024**2

if __name__=='__main__':
    raise SystemExit(0 if ready() else 1)
