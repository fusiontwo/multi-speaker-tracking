"""Exercise the real batch state machine and subprocess monitor with tiny CPU-only fixtures."""
from contextlib import ExitStack, redirect_stdout
import fcntl
import gzip
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import batch as b
import direct as d


class BatchTest(unittest.TestCase):
    def test_boundary_values_and_gpu_clients(self):
        budget = dict(capture=b.CAPTURE, temp=999)
        need = sum(budget.values())
        for free, ram in [(need-1, 40*b.GiB), (need, 18*b.GiB)]:
            with self.assertRaises(b.Deferred):
                b.budget_check(free, ram, budget, "segments")
        b.budget_check(need, 18*b.GiB+1, budget, "segments")
        with self.assertRaises(b.Deferred):
            b.check_gpu(dict(free_mib=16000, compute_pids=[12]), "oracle")
        with self.assertRaises(b.Deferred):
            b.check_gpu(dict(free_mib=100, compute_pids=[]), "segments")

    def test_swallowed_driver_failure_stops_live_process(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(b, "SAMPLE_SECONDS", 0.02):
            folder = Path(tmp)
            (folder/"memory.current").write_text("500")
            stats = dict(peak_sampled_cgroup_bytes=0, min_available_ram_bytes=40*b.GiB, min_disk_free_bytes=200*b.GiB,
                         process_seconds=0.0, gpu_process_hours=0.0)
            cmd = [sys.executable, "-c", "import time; print('Failed to process cut x', flush=True); time.sleep(60)"]
            with patch.object(b, "available_ram", return_value=40*b.GiB), patch.object(
                    b.shutil, "disk_usage", return_value=SimpleNamespace(free=90*b.GiB)):
                with self.assertRaisesRegex(RuntimeError, "failed cut"):
                    b.run_child(cmd, {}, folder, "driver", folder, None, None, stats)
            self.assertLess(stats["process_seconds"], 10)

    def test_failure_resume_dependency_and_peaks(self):
        with tempfile.TemporaryDirectory() as tmpdir, ExitStack() as stack:
            root = Path(tmpdir)
            work = root / "outputs"
            work.mkdir()
            ref = root / "ref.jsonl.gz"
            cut = dict(id="one-0", type="MonoCut", recording={"id":"one"}, supervisions=[{"speaker":"S"}])
            with gzip.open(ref,"wt") as stream:
                stream.write(json.dumps(cut)+"\n")
            group = root / "fixture-cgroup"
            group.mkdir()
            (group/"memory.current").write_text("123456")
            (group/"memory.events").write_text("oom 0\noom_kill 0\n")
            pairs = d.ids([cut])
            estimate = b.read(Path(__file__).with_name("resources.json"))
            installs = {s:(root/s, Path(sys.executable), Path(sys.executable)) for s in "ab"}
            cache = dict(group=group, estimate=estimate, installs=installs,
                         rosters={s:(ref, pairs, {"sha":d.sha(ref)}) for s in d.SPECS},
                         models={True:{"driver":"pin"},False:{"decoder":"pin"}})
            def commands(installation, reference, segments):
                failure = installation == installs["a"] and "libri3-both/segments-1" in str(segments)
                driver = ("import sys;print('CUDA out of memory (fixture)');sys.exit(2)" if failure else
                          "from pathlib import Path; p=Path('rttm');p.mkdir();(p/'one.rttm').write_text('RTTM fixture')")
                convert = "import shutil,sys;shutil.copyfile(sys.argv[1],sys.argv[2])"
                decode = ("from pathlib import Path;Path('all_session_wer.csv').write_text("
                          "'session_id,tcp_errors,tcp_length\\none,1,5\\n');"
                          "print(\"Metrics {'test_one_tcp_errors': 1, 'test_one_tcp_length': 5, "
                          "'test_one_tcp_wer': 0.2, 'test_one_runtime': 0.1}\")")
                return dict(driver=[sys.executable,"-c",driver], convert=[sys.executable,"-c",convert,str(ref),str(segments/ref.name)],
                            oracle=[sys.executable,"-c",decode], diar=[sys.executable,"-c",decode,str(segments)])
            gpu_checks = []
            def fake_gpu(index, clients=False):
                for lock_name in ("large-gpu.lock","dicow-second-gpu.lock"):
                    with (root/lock_name).open("a") as guard:
                        with self.assertRaises(BlockingIOError):
                            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
                gpu_checks.append(clients)
                return dict(uuid="test-cpu-only",free_mib=15000,used_mib=500,total_mib=15500,
                            util_pct=50,compute_pids=[])
            for obj, name, value in [(d,"ROOT",root),(d,"WORK",work),(d,"commands",commands),
                        (d,"environment",lambda *a,**k: dict(os.environ,CUDA_VISIBLE_DEVICES="")),
                        (b,"runtime_cuda",lambda python,env: {"torch":"fixture","device":"fixture"}),
                        (b,"gpu_info",fake_gpu),(b,"available_ram",lambda:32*b.GiB),
                        (b.shutil,"disk_usage",lambda p:SimpleNamespace(free=100*b.GiB))]:
                stack.enter_context(patch.object(obj,name,value))
            stack.enter_context(redirect_stdout(io.StringIO()))
            args = SimpleNamespace(retry=[],gpu=0)
            journal = work / "test.jsonl"
            def run(key,mask):
                return b.perform(key,cache,mask,args,journal)
            def report(row):
                b.emit(journal,row)
            statuses = b.sequence(run,report)
            self.assertEqual(list(statuses)[:2],["libri3-both/segments/a","libri3-both/segments/b"])
            self.assertEqual(statuses["libri3-both/segments/a"],"failed")
            self.assertEqual(statuses["libri3-both/diar/a"],"blocked_driver")
            self.assertEqual(list(statuses.values()).count("completed"),10)
            failed = work/"a/libri3-both/segments-1"
            self.assertTrue(b.read(failed/"failure.json")["oom_or_batch_memory_error"])
            stats = b.read(failed/"telemetry.json")
            self.assertGreater(stats["gpu_process_hours"],0)
            self.assertEqual(stats["peak_sampled_cgroup_bytes"],123456)
            self.assertEqual(stats["peak_sampled_board_mib"],500)
            self.assertGreater(stats["board_util_hours_estimate"],0)
            count = len(gpu_checks)
            saved = {p:(d.sha(p),p.stat().st_mtime_ns) for p in work.rglob("result.json")}
            self.assertEqual(list(b.sequence(run,report).values()).count("reused"),10)
            self.assertEqual(len(gpu_checks),count)
            self.assertFalse((failed.parent/"segments-2").exists())
            args.retry=["libri3-both/segments/a"]
            self.assertEqual(list(b.sequence(run,report).values()).count("completed"),2)
            self.assertEqual(saved,{p:(d.sha(p),p.stat().st_mtime_ns) for p in saved})
            args.retry=[]
            self.assertEqual(list(b.sequence(run,report).values()).count("reused"),12)
            # Stale masks fail closed even when a decode receipt exists.
            (work/"b/nsf/segments-1/rttm/one.rttm").write_text("changed")
            statuses=b.sequence(run,report)
            self.assertEqual(statuses["nsf/segments/b"],"failed")
            self.assertEqual(statuses["nsf/diar/b"],"blocked_driver")
            self.assertEqual(statuses["nsf/oracle/b"],"reused")


if __name__ == "__main__":
    unittest.main(verbosity=2)
