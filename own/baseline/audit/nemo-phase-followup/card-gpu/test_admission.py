"""Admission regressions. CUDA and GPU subprocesses are mocked."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import admission as a
import launch


def host():
    return dict(cpu=dict(host_idle_cpus=2, required_host_idle_cpus=2, allowed_idle_cpus=1),
                available_ram_bytes=22*a.GIB, required_ram_bytes=22*a.GIB, volumes=[])


def gpu(total=a.MIN_CAPACITY, free=a.MIN_FREE, pids=()):
    return dict(uuid="GPU-test", compute_pids=list(pids), **a.memory_reading(total, free))


def torch_reading(total, free):
    cuda = Mock()
    cuda.device_count.return_value = 1
    cuda.get_device_properties.return_value = SimpleNamespace(total_memory=total)
    cuda.mem_get_info.return_value = (free, total)
    cuda.is_bf16_supported.return_value = True
    reading = a.torch_snapshot(cuda)
    cuda.mem_get_info.assert_called_once_with(0)
    return reading


class AdmissionTest(unittest.TestCase):
    def test_nvml_and_torch_accept_decimal_boundary_and_24564_MiB(self):
        for total in (24_000_000_000, 24564*a.MIB):
            with self.subTest(total=total), patch.object(a, "nvml_memory", return_value=a.memory_reading(total,a.MIN_FREE)), \
                    patch.object(a.subprocess, "check_output", side_effect=["GPU-test, test device, driver", ""]):
                nvml = a.gpu_snapshot("0")
                runtime = torch_reading(total, a.MIN_FREE)
                self.assertTrue(a.admission("inference",host(),nvml,runtime)["eligible"])
                self.assertEqual(nvml["free_MiB"],22528)
                self.assertLess(nvml["total_MiB"],24576)

    def test_one_byte_below_capacity_refused_by_either_observer(self):
        for nvml,runtime in [(gpu(total=a.MIN_CAPACITY-1),None),
                             (gpu(),torch_reading(a.MIN_CAPACITY-1,a.MIN_FREE))]:
            with self.subTest(nvml=nvml["total_bytes"]), self.assertRaisesRegex(a.Refused,"capacity"):
                a.admission("inference",host(),nvml,runtime)

    def test_idle_gpu_with_one_byte_too_little_free_refused_before_cuda(self):
        with patch.object(a,"gpu_snapshot",return_value=gpu(free=a.MIN_FREE-1)), \
                patch.object(a,"host_snapshot",return_value=host()), patch.object(launch.subprocess,"check_output") as child, \
                self.assertRaisesRegex(a.Refused,"insufficient free VRAM"):
            launch.check_stage("case/inference",Path("."),Path("."),3600,"GPU-test","python")
        child.assert_not_called()

    def test_busy_selected_device_refused_with_sufficient_free_memory(self):
        with self.assertRaisesRegex(a.Refused,"active compute client"):
            a.admission("initial",host(),gpu(pids=[123]))

    def test_torch_observes_low_free_with_plenty_reported_by_nvml(self):
        low = torch_reading(24564*a.MIB,a.MIN_FREE-1)
        with patch.object(a,"gpu_snapshot",return_value=gpu()), patch.object(a,"host_snapshot",return_value=host()), \
                patch.object(launch.subprocess,"check_output",return_value=json.dumps(low)), \
                self.assertRaisesRegex(a.Refused,"PyTorch: insufficient free VRAM"):
            launch.check_stage("case/inference",Path("."),Path("."),3600,"GPU-test","python")

    def test_free_vram_is_queried_again_after_probe_and_for_next_job(self):
        runtime = torch_reading(a.MIN_CAPACITY,a.MIN_FREE)
        for snapshots in ([gpu(),gpu(free=a.MIN_FREE-1)], [gpu(),gpu(),gpu(free=a.MIN_FREE-1)]):
            with self.subTest(readings=len(snapshots)), patch.object(a,"gpu_snapshot",side_effect=snapshots) as nvml, \
                    patch.object(a,"host_snapshot",return_value=host()), \
                    patch.object(launch.subprocess,"check_output",return_value=json.dumps(runtime)) as child:
                if len(snapshots)==3:
                    launch.check_stage("job1/inference",Path("."),Path("."),3600,"GPU-test","python")
                with self.assertRaisesRegex(a.Refused,"insufficient free VRAM"):
                    launch.check_stage("job2/inference",Path("."),Path("."),3600,"GPU-test","python")
                self.assertEqual(nvml.call_count,len(snapshots))
                self.assertEqual(child.call_count,1)

    def test_capture_budget_shared_and_separate_volumes(self):
        free = 36_686_400_000
        with patch.object(a,"volume",return_value=(1,"/output",free)):
            shared = a.disk_snapshot(Path("/output"),Path("/tmp"),Path("/capture"),a.INFER_SECONDS)
        self.assertEqual([r["required_bytes"] for r in shared],[free])
        h = dict(host(),volumes=shared)
        self.assertTrue(a.admission("inference",h,gpu())["eligible"])
        shared[0]["free_bytes"] -= 1
        with self.assertRaisesRegex(a.Refused,"disk"):
            a.admission("inference",h,gpu())
        with patch.object(a,"volume",side_effect=[(1,"/output",2_000_000_000), (1,"/tmp",2_000_000_000),
                                                  (2,"/capture",0), (2,"/capture",0)]):
            split = a.disk_snapshot(Path("/output"),Path("/tmp"),Path("/capture"),a.SCORE_SECONDS)
        self.assertEqual([r["required_bytes"] for r in split],[2_000_000_000,31_307_200_000])
        with self.assertRaisesRegex(a.Refused,"disk space on /capture"):
            a.admission("score",dict(host(),volumes=split))

    def test_busy_cpu_and_low_host_memory_refuse_cpu_stage(self):
        h = host()
        h["cpu"]["host_idle_cpus"] = 1.99
        with self.assertRaisesRegex(a.Refused,"idle CPU"):
            a.admission("score", h)
        h = host()
        h["available_ram_bytes"] -= 1
        with self.assertRaisesRegex(a.Refused,"host RAM"):
            a.admission("score", h)

    def test_launcher_stops_before_second_inference_when_free_memory_drops(self):
        jobs = [dict(stack="cu13",channel="sdm",latency=lat) for lat in ("30.4","1.04")]
        reg = dict(jobs=jobs,channels={"sdm":dict(ids_sha256="mock",rows=[dict(id="meeting")])})
        reading = torch_reading(a.MIN_CAPACITY,a.MIN_FREE)
        executed = []
        with tempfile.TemporaryDirectory() as tmp:
            art = Path(tmp)
            register = art/"mock-registration.json"
            launch.write(register,reg)
            output = art/"results"
            def prepare(_art,_reg,job,dest):
                label = "-".join(job[k] for k in ("stack","channel","latency"))
                (dest/label).mkdir()
                (dest/label/"audio.jsonl").write_text("{}\n")
                return label,["mock-inference"]
            def execute(cmd,cwd,**kwargs):
                executed.append((cwd.name,cmd[0]))
                if cmd==["mock-inference"]:
                    (cwd/"predictions.pt").write_bytes(b"mock")
                    (cwd/"rttm").mkdir()
                    (cwd/"rttm/meeting.rttm").touch()
                else:
                    launch.write(cwd/"score.json",{"recordings":1})
            snapshots = [gpu()]*7 + [gpu(free=a.MIN_FREE-1)]  # initial, two installs (2 each), first job (2), second job
            with patch.object(sys,"argv",["launch.py","run","--archive",tmp,"--output",str(output)]), \
                    patch.object(launch,"REGISTER",register), patch.object(launch,"preflight",return_value={"registration_sha256":"mock"}), \
                    patch.object(a,"host_snapshot",return_value=host()), patch.object(a,"gpu_snapshot",side_effect=snapshots), \
                    patch.object(launch.subprocess,"check_output",return_value=json.dumps(reading)), \
                    patch.object(launch,"prepare",side_effect=prepare), patch.object(launch.subprocess,"run",side_effect=execute), \
                    self.assertRaisesRegex(a.Refused,"insufficient free VRAM"):
                launch.main()
            self.assertEqual([name for name,_ in executed],["cu13-sdm-30.4"]*2)
            self.assertFalse((output/"cu13-sdm-1.04").exists())
            self.assertFalse(launch.read(output/"cu13-sdm-1.04-admission.json")["eligible"])


if __name__=="__main__":
    unittest.main(verbosity=2)
