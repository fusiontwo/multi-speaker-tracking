"""Export a frozen development operating point bound to the local TA checkpoint."""
import argparse
import json
from pathlib import Path

from evaluation.io import digest
from scripts.serial_experiments import save


def export(qualification, checkpoint, output):
    protocol = qualification/'protocol.json'
    receipt = qualification/'dev_threshold.json'
    spec = json.loads(protocol.read_text())
    dev = json.loads(receipt.read_text())
    weights = digest(checkpoint)
    if (dev['protocol_sha'] != digest(protocol) or spec['weights'] != weights
            or len(spec['dev']) != len(set(spec['dev'])) or not spec['dev']
            or set(spec['dev']) & set(spec['test']) or len(spec['dev']) != dev['dev_recordings']):
        raise ValueError('Development roster or model does not match the frozen selection')
    grid = spec['grid']
    if {float(k) for k in dev['rates']} != set(grid):
        raise ValueError('Development selection grid differs')
    selected = min(grid, key=lambda v: (dev['rates'][str(v)], abs(v-.5)))
    if selected != dev['threshold'] or dev['existence'] != spec['existence']:
        raise ValueError('Different operating point')
    result = dict(dataset='notsofar', checkpoint_sha256=weights, activity_threshold=selected,
                  existence_threshold=dev['existence'], development_receipt_sha256=digest(receipt),
                  selection=f"{len(spec['dev'])} development meetings only")
    if output.is_file():
        if json.loads(output.read_text()) != result:
            raise ValueError('Conflicting inference profile')
    else:
        output.parent.mkdir(parents=True,exist_ok=True)
        save(output,result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--qualification',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(export(**vars(args)),indent=2))


if __name__=='__main__':
    main()
