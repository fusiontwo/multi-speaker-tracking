"""Live process and checkpoint state; never infer running from a saved launch command."""
import argparse
import json
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('run'); args = parser.parse_args()
    root = Path(args.run)
    state = json.loads((root/'status.json').read_text())
    process = Path('/proc')/str(state['pid'])/'cmdline'
    live = False
    if process.exists():
        command = process.read_bytes().split(b'\0')
        live = b'baselines.spatialnet.train_streaming' in command and str(root).encode() in command
    state['process_alive_with_matching_command'] = live
    state['last_status_age_seconds'] = time.time()-state['time_unix']
    state['completion_receipt_exists'] = (root/'completion.json').is_file()
    if not live and not state['completion_receipt_exists']:
        state['status'] = 'not_running_and_incomplete'
    print(json.dumps(state, indent=2))


if __name__ == '__main__': main()
