#!/usr/bin/env python3
"""Watch this download and send one desktop notification after verification."""

import datetime
import fcntl
import json
import os
import subprocess
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".download"


def read_json(path):
    return json.loads(path.read_text())


def notify(title, body):
    result = subprocess.run(
        ["notify-send", "--app-name=ICSI 다운로드", "--urgency=normal",
         "--expire-time=0", title, body], capture_output=True, text=True, timeout=20
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "Desktop notification failed")


def supervisor_running():
    try:
        pid = int((CACHE / "runner.pid").read_text())
        command = Path(f"/proc/{pid}/cmdline").read_bytes()
        cwd = Path(f"/proc/{pid}/cwd").resolve()
        return b"run_download.sh" in command and cwd == ROOT
    except (OSError, ValueError):
        return False


def completed_report():
    try:
        downloaded = read_json(ROOT / "download_report.json")
        verified = read_json(ROOT / "verification_report.json")
        manifest = read_json(ROOT / "download_manifest.json")
        state = read_json(CACHE / "completed.json")
        count = len(manifest["files"])
        if not all(r.get("complete") and r.get("completed_files") == count
                   and not r.get("failures") for r in (downloaded, verified)):
            return None
        if verified["finished_at"] < downloaded["finished_at"]:
            return None
        for entry in manifest["files"]:
            name = entry["path"]
            if (ROOT / name).stat().st_size != state[name]["size"]:
                return None
        types = Counter(Path(e["path"]).suffix for e in manifest["files"])
        return {
            "files": count, "meetings": len(manifest["meetings"]),
            "bytes": verified["total_bytes"], "types": dict(types),
            "verified_at": verified["finished_at"],
        }
    except (OSError, ValueError, KeyError):
        return None


def main():
    CACHE.mkdir(exist_ok=True)
    lock = (CACHE / "completion_notifier.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("A completion notifier is already running")
    (CACHE / "completion_notifier.pid").write_text(str(os.getpid()) + "\n")
    receipt_path = CACHE / "completion_notification.json"
    print("Watching for a complete download and successful final verification.", flush=True)
    while True:
        try:
            report = completed_report()
            if report:
                if receipt_path.exists():
                    receipt = read_json(receipt_path)
                    if receipt.get("verified_at") == report["verified_at"]:
                        return
                types = report["types"]
                body = (
                    f"{report['meetings']}개 회의, {report['files']:,}개 파일 "
                    f"({report['bytes'] / 1e9:.2f} GB) 다운로드 및 검증 완료.\n"
                    f"개별 채널 SPH {types.get('.sph', 0)}개, "
                    f"혼합 WAV {types.get('.wav', 0)}개, "
                    f"주석 ZIP {types.get('.zip', 0)}개.\n저장 위치: {ROOT}"
                )
                (ROOT / "DOWNLOAD_COMPLETE.txt").write_text(
                    body + "\n검증 완료 시각(UTC): " + report["verified_at"]
                    + "\n상세 결과: verification_report.json\n"
                )
                notify("ICSI 전체 다운로드·검증 완료", body)
                report["notification_sent_at"] = datetime.datetime.now(
                    datetime.timezone.utc).isoformat()
                receipt_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
                print("Completion notification sent.", flush=True)
                return
            if not supervisor_running():
                notify("ICSI 다운로드 중단 확인 필요",
                       "전체 다운로드·검증이 끝나기 전에 실행기가 종료됐습니다.\n"
                       f"확인할 로그: {ROOT / 'download.log'}")
                raise SystemExit("Downloader stopped before verified completion")
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
            print(f"Notification check will retry: {exc}", flush=True)
        time.sleep(30)


if __name__ == "__main__":
    main()
