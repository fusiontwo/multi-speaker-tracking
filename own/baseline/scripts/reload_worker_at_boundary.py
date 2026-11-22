"""Apply an updated supervisor between completed experiments, without interrupting a decoder."""
import os
from pathlib import Path
import subprocess
from evaluation.io import digest
from scripts.serial_experiments import LOG, save


def main():
    unit='multispeaker-baselines.service'
    pid=int(subprocess.check_output(['systemctl','--user','show',unit,'--property=MainPID','--value'],text=True))
    if pid!=os.getppid():
        raise RuntimeError('Requires an experiment boundary in the supervised service')
    receipt=LOG/'supervisor_upgrade.json'
    save(receipt,dict(previous_pid=pid,boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                      supervisor_sha256=digest('scripts/serial_experiments.py')))
    try:
        subprocess.run(['systemctl','--user','--no-block','restart',unit],check=True)
    except subprocess.CalledProcessError:
        receipt.unlink()
        raise


if __name__=='__main__':
    main()
