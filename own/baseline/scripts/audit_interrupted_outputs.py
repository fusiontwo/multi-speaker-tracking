"""Verify native group receipts after the crash and preserve incomplete groups for reprocessing."""
import json
from pathlib import Path
from evaluation.io import digest
from scripts.serial_experiments import save

ROOT=Path('results/metrics')
OUT=Path('results/logs/host_incident_20261122')


def main():
    ledger=OUT/'group_integrity.json'
    if ledger.exists():return
    results={}
    incomplete=OUT/'quarantined'
    incomplete.mkdir(exist_ok=True)
    for run,unit,pattern,files in [
        ('notsofar_timed_asr/test','meetings','*/complete.json',{'word_sha256':'ctm.jsonl'}),
        ('spatialnet_thousand_updates_libricss','utterances','groups/*/completion.json',{'scored_sha256':'scored.jsonl','separation_sha256':'separation.jsonl'})]:
        root=ROOT/run
        protocol=digest(root/'protocol.json')
        ok=[];invalid=[]
        for path in sorted(root.glob(pattern)):
            try:
                rec=json.loads(path.read_text())
                if rec.get('protocol_sha256',rec.get('prefix'))!=protocol:
                    raise ValueError('Protocol mismatch')
                for key,name in files.items():
                    if digest(path.parent/name)!=rec[key]:raise ValueError('Corrupt native result '+name)
            except (ValueError,KeyError,FileNotFoundError) as exc:
                destination=incomplete/(root.parent.name+'_'+root.name+'_'+path.parent.name)
                invalid.append(dict(receipt=str(path),bytes=path.stat().st_size,sha256=digest(path),error=str(exc),retained=str(destination)))
                path.parent.rename(destination)
                continue
            ok.append(dict(group=path.parent.name,units=rec.get('utterances',1),receipt_sha256=digest(path)))
        results[run]=dict(unit=unit,verified=sum(v['units'] for v in ok),groups=ok,invalid=invalid)
    save(ledger,results)


if __name__=='__main__':
    main()
