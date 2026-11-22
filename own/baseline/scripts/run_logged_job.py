"""Run a command with a durable log and an explicit exit-code receipt.

The caller may start this wrapper in a separate session for long validations.
A running receipt is never evidence of successful completion.
"""
from pathlib import Path
import argparse
import datetime
import json
import os
import subprocess
import time


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--log',required=True)
    parser.add_argument('--receipt',required=True)
    parser.add_argument('command',nargs=argparse.REMAINDER)
    args=parser.parse_args();command=args.command
    if command and command[0]=='--':command=command[1:]
    if not command:parser.error('A command is required')
    receipt=Path(args.receipt);log=Path(args.log)
    if receipt.exists() or log.exists():raise FileExistsError('Preserve previous receipts and logs; choose new paths')
    receipt.parent.mkdir(parents=True,exist_ok=True);log.parent.mkdir(parents=True,exist_ok=True)
    info=dict(command=command,cwd=os.getcwd(),wrapper_pid=os.getpid(),status='running',
              started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    receipt.write_text(json.dumps(info,indent=2));begin=time.perf_counter()
    with log.open('w') as stream:
        result=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,check=False)
    info.update(status='completed' if result.returncode==0 else 'failed',returncode=result.returncode,
                elapsed_seconds=time.perf_counter()-begin,
                ended_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    temporary=receipt.with_suffix(receipt.suffix+'.tmp')
    temporary.write_text(json.dumps(info,indent=2));temporary.replace(receipt)
    raise SystemExit(result.returncode)


if __name__=='__main__':main()
