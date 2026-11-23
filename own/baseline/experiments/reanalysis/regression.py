"""Minimal PATSE audit failure when all registered synthetic inputs are absent."""
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from experiments.reanalysis.census import OUT
from experiments import independent_patse_audit as current


def main():
    source='own/baseline/experiments/independent_patse_audit.py'
    historical=subprocess.check_output(['git','show','41b77abb9:'+source],text=True)
    old={'__name__':'historical_patse_audit'}
    exec(compile(historical,source,'exec'),old)
    with TemporaryDirectory(dir='/dev/shm') as temp:
        folder=Path(temp);old['SCRATCH']=folder;old['OUT']=folder/'old.json'
        old['main']()
        archived=json.loads(old['OUT'].read_text())
        current.SCRATCH=folder;current.OUT=folder/'new.json'
        try:
            current.main()
        except FileNotFoundError as exc:
            assert 'Missing registered PATSE evaluation input' in str(exc)
            error=type(exc).__name__
        else:
            raise AssertionError('Empty PATSE cohort quietly accepted')
        assert len(archived['rooms'])==0 and not current.OUT.exists()
        (OUT/'validation/patse_missing_cache.json').write_text(json.dumps(dict(base='41b77abb9',previous_synthetic_targets=0,
                    previous_physical_targets=len(archived['locata']),corrected_exception=error,corrected_report_emitted=False),indent=2)+'\n')


if __name__=='__main__':
    main()
