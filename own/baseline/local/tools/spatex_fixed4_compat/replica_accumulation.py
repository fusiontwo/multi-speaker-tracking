"""Execute the random streams, sample groups and BatchNorm updates of the published one-scene ranks."""
from itertools import chain

import torch
from torch.utils.data.distributed import DistributedSampler


class InterleavedRanks:
    """One microbatch per distributed rank, including DistributedSampler's tail padding."""

    def __init__(self, dataset, ranks, seed, shuffle=True):
        self.samplers = [DistributedSampler(dataset, num_replicas=ranks, rank=i, shuffle=shuffle, seed=seed)
                         for i in range(ranks)]

    def set_epoch(self, epoch):
        for sampler in self.samplers:
            sampler.set_epoch(epoch)

    def __iter__(self):
        return chain.from_iterable(zip(*self.samplers, strict=True))

    def __len__(self):
        return len(self.samplers) * len(self.samplers[0])


class ReplicaState:
    """Preserve per-rank dropout streams and DDP's rank-zero BatchNorm buffer broadcasts."""

    def __init__(self, device, seeds, model):
        self.device = torch.device(device)
        self.generators = [dict(cpu=torch.Generator().manual_seed(seed).get_state()) for seed in seeds]
        if self.device.type == 'cuda':
            for state, seed in zip(self.generators, seeds, strict=True):
                state['cuda'] = torch.Generator(device=self.device).manual_seed(seed).get_state()
        self.buffers = [b for module in model.modules()
                        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)
                        for b in module.buffers(recurse=False)]

    def restore_stream(self, rank):
        stream = self.generators[rank]
        torch.set_rng_state(stream['cpu'])
        if self.device.type == 'cuda':
            torch.cuda.set_rng_state(stream['cuda'], self.device)

    @torch.no_grad()
    def begin(self, batch_index):
        rank = batch_index % len(self.generators)
        if rank == 0:
            self.previous = [b.clone() for b in self.buffers]
        else:
            for buffer, initial in zip(self.buffers, self.previous, strict=True):
                buffer.copy_(initial)
        self.restore_stream(rank)

    @torch.no_grad()
    def finish(self, batch_index):
        rank = batch_index % len(self.generators)
        self.generators[rank]['cpu'] = torch.get_rng_state()
        if self.device.type == 'cuda':
            self.generators[rank]['cuda'] = torch.cuda.get_rng_state(self.device)
        if rank == 0:
            self.rank_zero = [b.clone() for b in self.buffers]
        else:
            for buffer, updated in zip(self.buffers, self.rank_zero, strict=True):
                buffer.copy_(updated)
            self.restore_stream(0)
