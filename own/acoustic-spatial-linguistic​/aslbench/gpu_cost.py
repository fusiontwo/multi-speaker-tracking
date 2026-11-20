"""Measured GPU board energy counters and PyTorch allocator peaks."""
import time
import torch

class GpuCost:
    def __init__(self):
        self.error=None;self.handle=None;self.energy=None
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();self.started=time.time()
        try:
            import pynvml
            pynvml.nvmlInit();self.nvml=pynvml;self.handle=pynvml.nvmlDeviceGetHandleByIndex(0)
            self.energy=pynvml.nvmlDeviceGetTotalEnergyConsumption(self.handle)
        except Exception as e:self.error=type(e).__name__+': '+str(e)
    def finish(self):
        torch.cuda.synchronize();result=dict(started_unix=self.started,ended_unix=time.time(),
            peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(),gpu_energy_joules=None,
            energy_scope='Whole GPU board counter during inference; includes idle/other GPU load, excludes CPU and model loading')
        if self.energy is not None:
            try:result['gpu_energy_joules']=(self.nvml.nvmlDeviceGetTotalEnergyConsumption(self.handle)-self.energy)/1000.
            except Exception as e:self.error=type(e).__name__+': '+str(e)
        if self.error:result['energy_error']=self.error
        return result
