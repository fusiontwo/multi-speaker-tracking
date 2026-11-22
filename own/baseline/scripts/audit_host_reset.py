"""Recover EFI crash records from journald and inventory surviving experiment receipts."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

OUT = Path('results/logs/host_incident_20261122')
BOOT = 'cca28d9c9bd1486c92c24f110695dafb'
PREVIOUS = 'db64f1dbecc64f5ca50b68f5244a27ef'
M = Path('results/metrics')


def read(*argv):
    return subprocess.run(argv, check=True, capture_output=True, text=True, env=dict(os.environ, LC_ALL='C')).stdout


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    parts = {}
    for record in read('journalctl', '-b', BOOT, 'SYSLOG_IDENTIFIER=systemd-pstore', '-o', 'json').splitlines():
        value = json.loads(record)['FILE']
        if isinstance(value, list):
            value = bytes(value).decode(errors='replace')
        match = re.match(r'Panic#1 Part(\d+)', value)
        if match:
            parts[int(match[1])] = value
    if set(parts) != set(range(1, 21)):
        raise ValueError('Incomplete persistent crash dump')
    crash = '\n'.join(parts[i] for i in sorted(parts, reverse=True))
    evidence = re.search(r'Kernel panic - not syncing: [^\n]+', crash).group()
    (OUT/'efi_kernel_panic.txt').write_text(crash)
    sar = read('sar','-r','-S','-q','-u','-f','/var/log/sysstat/sa22','-s','04:50:00','-e','05:15:00')
    (OUT/'sysstat.txt').write_text(sar)
    summary = dict(previous_boot=PREVIOUS, boot=BOOT, panic=evidence, efi_fragments=len(parts),
                   dump_sha256=hashlib.sha256(crash.encode()).hexdigest(), reboot_reason=read('journalctl','-k','-b',BOOT,'-g','Previous system reset reason').strip(),
                   comparison_previous_start=read('journalctl','-k','-b',PREVIOUS,'-g','Previous system reset reason').strip(),
                   current_policy=read('sysctl','vm.panic_on_oom','kernel.panic','kernel.panic_on_oops').splitlines())
    for subset in [100,360]:
        inventory = Path(f'data_external/spatialnet_original/librispeech_{subset}_files.jsonl')
        counts = dict(present=0, missing=0, missing_bytes=0)
        for line in inventory.open():
            item = json.loads(line)
            path = Path(item['path'])
            if path.suffix == '.flac':
                if path.is_file() and path.stat().st_size == item['bytes']:
                    counts['present'] += 1
                else:
                    counts['missing'] += 1
                    counts['missing_bytes'] += item['bytes']
        summary['source_at_audit_'+str(subset)] = counts
    summary['receipts_at_audit'] = dict(patse_geometry=len(list((M/'patse_replay_geometric/full_streamed/recordings').glob('*.json'))),
        spatialnet_utterances=sum(json.loads(p.read_text())['utterances'] for p in (M/'spatialnet_thousand_updates_libricss/groups').glob('*/completion.json')),
        timed_meetings=len(list((M/'notsofar_timed_asr/test').glob('*/complete.json'))))
    destination = OUT/'boot_audit.json'
    if not destination.exists():
        destination.write_text(json.dumps(summary, indent=2)+'\n')
    print(destination.read_text())


if __name__ == '__main__':
    main()
