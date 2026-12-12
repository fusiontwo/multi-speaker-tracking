"""Verify the 00:23:18 KST previous-boot EFI panic dump from systemd's read-only journal."""
import hashlib
import csv
import json
import os
from pathlib import Path
import re
import subprocess
from datetime import datetime
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
BOOT_ID = '61e8102bc4fe436fa0446e40ed9c7039'
PANIC_EPOCH = 1796311398
CMD = ['journalctl', '-b', BOOT_ID, '--no-pager', '-o', 'json', '-g', f'dmesg-efi_pstore-{PANIC_EPOCH}']
KST = ZoneInfo('Asia/Seoul')


def extract():
    records = [json.loads(line) for line in subprocess.check_output(CMD).splitlines()]
    pieces, hashes = {}, {}
    for r in records:
        assert r['_UID'] == '0' and r['_BOOT_ID'] == BOOT_ID and r['SYSLOG_IDENTIFIER']=='systemd-pstore'
        m = re.fullmatch(r'PStore (dmesg-efi_pstore-\d+) moved to (\S+)', r['MESSAGE'])
        assert m and Path(m[2]).parent == Path('/var/lib/systemd/pstore')/str(PANIC_EPOCH)/'001'
        raw = r['FILE'].encode() if isinstance(r['FILE'],str) else bytes(r['FILE'])
        h, data = raw.split(b'\n',1)
        number = int(re.fullmatch(rb'Panic#1 Part(\d+)',h)[1])
        assert m[1] == f'dmesg-efi_pstore-{PANIC_EPOCH}{number:02d}001' and number not in pieces
        pieces[number]=data
        hashes[number]=dict(file=m[1],sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),
                            journal_cursor=r['__CURSOR'])
    assert set(pieces)==set(range(1,22))
    merged=b''.join(pieces[i] for i in sorted(pieces,reverse=True))
    lines=merged.decode().splitlines()
    panic,=[l for l in lines if 'Kernel panic - not syncing:' in l]
    assert 'Out of memory: system-wide panic_on_oom is enabled' in panic
    trace=[m[1] for l in lines if (m:=re.match(r'^<4>\[[\d.]+\]\s+([\w.]+)\+0x[\da-f]+/0x[\da-f]+',l))]
    assert {'panic','out_of_memory','__alloc_pages_may_oom'}.issubset(trace)
    caller,=[l for l in lines if 'CPU: ' in l and 'Comm: ' in l]
    procs=[]
    for line in lines:
        m=re.match(r'^<6>\[[\d.]+\] \[\s*(\d+)\]\s+((?:-?\d+\s+){10})(.*)$',line)
        if m:
            values=list(map(int,m[2].split()))
            assert values[3]==sum(values[4:7])
            procs.append(dict(pid=int(m[1]),comm=m[3],rss_pages=values[3],anon_pages=values[4],
                              file_pages=values[5],shmem_pages=values[6]))
    page=os.sysconf('SC_PAGE_SIZE')
    assert page==4096
    current={name:Path('/proc/sys',name.replace('.','/')).read_text().strip()
             for name in ['vm.panic_on_oom','kernel.panic','kernel.panic_on_oops','kernel.hardlockup_panic','kernel.softlockup_panic']}
    return dict(verified_at=datetime.now(KST).isoformat(),panic_at=datetime.fromtimestamp(PANIC_EPOCH,KST).isoformat(),
                panic_reason=panic,caller_context=caller,call_trace=trace,command=CMD,
                pieces=hashes,assembled_payload_sha256=hashlib.sha256(merged).hexdigest(),
                assembled_bytes=len(merged),page_bytes=page,intact_task_records=len(procs),
                largest_recorded_residents=sorted(procs,key=lambda r:-r['rss_pages'])[:6],
                sysctls_read_this_boot=current,
                interpretation='System-wide OOM caused panic. The allocator call trace names dockerd, without attributing sole memory exhaustion to it or to an experiment. RSS values are a snapshot and may share physical pages.',
                kernel_docs=['https://docs.kernel.org/admin-guide/sysctl/vm.html#panic-on-oom',
                             'https://docs.kernel.org/admin-guide/sysctl/kernel.html#panic'])


def pre_panic_memory():
    root=HERE.parents[2]
    source=root/'.artifacts/logs/resource-sampler-20261202.csv'
    with source.open() as stream:
        samples=[r for r in csv.DictReader(stream) if '2026-12-04 00:18:00' <= r['time'] <= '2026-12-04 00:23:18']
    assert len(samples)==20 and samples[-1]['time']=='2026-12-04 00:23:03'
    data=[dict(kst=r['time'],available_MiB=int(r['mem_available_mib']),swap_free_MiB_floor=int(r['swap_free_mib']),
               gpu_temperature_C=int(r['temp_c']),disk_free_GiB_floor=int(r['disk_free_gib'])) for r in samples]
    cmd=['sar','-S','-f','/var/log/sysstat/sa04','-s','00:00:00','-e','00:24:00']
    out=subprocess.check_output(cmd,text=True,env={**os.environ,'LC_ALL':'C','S_TIME_FORMAT':'ISO','TZ':'Asia/Seoul'})
    swap=[dict(time=r[0],free_KiB=int(r[1]),used_KiB=int(r[2])) for line in out.splitlines()
          if len(r:=line.split())==6 and r[0] in ('00:10:06','00:20:07')]
    assert len(swap)==2
    return dict(source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                sample_units='collector floors kB/1024 to MiB',samples=data,sar_command=cmd,independent_swap=swap,
                seconds_last_sample_before_panic=15,lowest_available_MiB=min(r['available_MiB'] for r in data))


if __name__=='__main__':
    out=HERE/'boot-20261204.json'
    doc=json.loads(out.read_bytes())
    proof=extract()
    old=doc.get('pstore_verification')
    if old:
        assert proof['assembled_payload_sha256']==old['assembled_payload_sha256']
    else:
        doc['termination_cause_at_00_55_KST']=doc['termination_cause']
        doc['termination_cause']='confirmed system-wide OOM kernel panic'
        doc['pstore_verification']=proof
    memory=pre_panic_memory()
    if not old or doc.get('pre_panic_memory')!=memory:
        doc['pre_panic_memory']=memory
        temp=out.with_suffix('.pending')
        with temp.open('w') as f:
            json.dump(doc,f,indent=2); f.write('\n'); f.flush(); os.fsync(f.fileno())
        temp.replace(out)
    print(proof['panic_at'],len(proof['pieces']),proof['panic_reason'])
