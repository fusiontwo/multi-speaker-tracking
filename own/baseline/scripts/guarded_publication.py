"""Publish a named milestone only after regenerating and verifying both reports."""
import json
from pathlib import Path
import sys
from scripts.publish_measured_results import main as publish
from evaluation.io import digest
from scripts.serial_experiments import save


def main():
    name,*sources=sys.argv[1:]
    if not name.replace('_','').isalnum() or not sources:
        raise ValueError('Name and source receipts required')
    checks={p:digest(p) for p in sources}
    publish()
    from scripts.requirement_register import main as register
    register()
    proof=Path('results/logs/measured_recovery_validation.json')
    evidence=json.loads(proof.read_text())
    save(Path('results/logs/serial_experiments')/(name+'.published.json'),
         dict(native_inputs=checks,validation_sha256=digest(proof),reports=evidence['reports'],figures=evidence['figure_formats_validated']))


if __name__=='__main__':
    main()
