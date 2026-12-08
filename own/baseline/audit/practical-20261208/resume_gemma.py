"""Continue the existing T1-first optimizer with its original guarded leases."""
import json
from pathlib import Path
import queue  # the archived experiment directory also contains a module named queue
import sys
import time

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent/'resolution-20261207'))
import serial
from lease import room_for_checkpoint


def main():
    final = here.parent/'final-20261206/gemma'
    receipt = final/'original-g3-11000/g3-verdict.json'
    while serial.gemma_step() < 11000:
        ck = final/'resume.pt'
        if not ck.is_file():
            raise FileNotFoundError(ck)
        if not room_for_checkpoint(ck.parent, ck.stat().st_size):
            time.sleep(60)
            continue
        serial.replay_gemma(11000)
    if serial.gemma_step() != 11000:
        raise ValueError('Unexpected T1-first optimizer position')
    serial.resume_receipt('gemma6', 90,
        ['env', 'GEMMA_EVALUATE_SAVED_STEP=11000', *serial.dispatch.SH('gemma')], receipt)
    if json.loads(receipt.read_text())['all_eight_expected_changes']:
        serial.resume_receipt('gemma6', 180,
            ['env', 'GEMMA_SCORE_LOCAL_11000=1', *serial.dispatch.SH('gemma')],
            here.parent/'resolution-20261207/gemma-local-final.json')


if __name__ == '__main__':
    main()
