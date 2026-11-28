"""Trace ArrayDPS trials step by step, either one official trial at a time or as one batch.

sequential  recipes/arraydps_spatial.run(): torch.manual_seed(seed); official Sampler.separate(); FCP projection.
joint       batched_sampler.separate_trials(kernels='joint'): every trial in one batch.
split       batched_sampler.separate_trials(kernels='split'): batched driver, official guided score per trial.

The state x at the start of every sampling step and the returned sample are stored per trial, together with
the reference-channel estimate and reconstruction SNR that the benchmark keeps.  Nothing is written outside
--out.  The reduced schedule is requested explicitly with --steps/--initialized-filter-step/--ref-loss-max-step
and --frames; every other setting comes from recipes/arraydps_spatial.build_sampler.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import threading
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
BASE = Path('/home/yereum/proj/multi-speaker/own/baseline')


def digest(data):
    return hashlib.sha256(data).hexdigest()


class RssPeak(threading.Thread):
    """Samples the resident set size every 50 ms (read-only)."""

    def __init__(self):
        super().__init__(daemon=True)
        self.page, self.peak, self.done = os.sysconf('SC_PAGE_SIZE'), 0, threading.Event()

    def now(self):
        return int(Path('/proc/self/statm').read_text().split()[1]) * self.page / 2 ** 20

    def run(self):
        while not self.done.wait(0.05):
            self.peak = max(self.peak, self.now())

    def finish(self):
        self.done.set()
        self.join()
        return max(self.peak, self.now())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--variant', choices=('equations', 'release-readme'), default='equations',
                        help='equations: the benchmark copy (paper C.2). release-readme: release 750ac2b with its README settings.')
    parser.add_argument('--mode', choices=('sequential', 'joint', 'split'), required=True)
    parser.add_argument('--mixture', type=Path, nargs='+',
                        default=[BASE / '.artifacts/data/arraydps/merl-2mix-test/0000/mix.flac'])
    parser.add_argument('--frames', type=int, nargs='+', default=[16000],
                        help='Leading frames kept from each mixture (0: all); one value, or one per mixture.')
    parser.add_argument('--speakers', type=int, choices=(2, 3), default=2)
    parser.add_argument('--channels', type=int, nargs='+', default=[1, 2, 3, 4])
    parser.add_argument('--steps', type=int, default=16)
    parser.add_argument('--initialized-filter-step', type=int, default=4)
    parser.add_argument('--ref-loss-max-step', type=int, default=8)
    parser.add_argument('--ref-loss-snr-threshold', type=float,
                        help='Override the reference-loss SNR gate (release variant only).')
    parser.add_argument('--seeds', type=int, nargs='+', required=True)
    parser.add_argument('--observation-of-trial', type=int, nargs='+', help='Mixture row of each seed (default 0).')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--deterministic', action='store_true',
                        help='torch.use_deterministic_algorithms(True); on CUDA also needs CUBLAS_WORKSPACE_CONFIG=:4096:8.')
    parser.add_argument('--no-states', action='store_true', help='Keep timings and outputs only.')
    parser.add_argument('--state-every', type=int, default=1,
                        help='Keep x at the start of every N-th step (the returned sample is always kept).')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    assert args.out.resolve().is_relative_to(HERE), 'traces stay in the scratchpad'
    rows = args.observation_of_trial or [0] * len(args.seeds)
    assert len(rows) == len(args.seeds) and set(rows) <= set(range(len(args.mixture)))

    # The recipe selects the source tree from sys.argv when it is imported.
    sys.argv = [sys.argv[0]] + (['--release-readme'] if args.variant == 'release-readme' else [])
    sys.path.insert(0, str(BASE / 'recipes'))
    sys.path.insert(0, str(HERE))
    import numpy as np
    import soundfile as sf
    import torch
    import arraydps_spatial as recipe
    from batched_sampler import batched

    torch.set_num_threads(args.threads)
    if args.deterministic:
        torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    audios = []
    kept_frames = args.frames * len(args.mixture) if len(args.frames) == 1 else args.frames
    assert len(kept_frames) == len(args.mixture)
    for path, frames in zip(args.mixture, kept_frames):
        audio, rate = sf.read(str(path), dtype='float32', always_2d=True)
        assert rate == 8000
        audio = audio[:, np.asarray(args.channels) - 1]
        audios.append(audio[:frames] if frames else audio)

    loading = time.perf_counter()
    sampler = recipe.build_sampler(args.speakers, len(args.channels), args.steps, device)
    loading = time.perf_counter() - loading
    official = dict(initialized_filter_step=sampler.initialized_filter_step, ref_loss_max_step=sampler.ref_loss_max_step,
                    ref_loss_snr_threshold=sampler.ref_loss_snr_threshold)
    sampler.initialized_filter_step = args.initialized_filter_step
    sampler.ref_loss_max_step = args.ref_loss_max_step
    if args.ref_loss_snr_threshold is not None:
        sampler.ref_loss_snr_threshold = args.ref_loss_snr_threshold
    module = sys.modules[type(sampler).__module__]
    fcp = sampler.spatialization

    # ---- observers: they read values and never change what is computed
    boundaries, states, snrs = [], [], []

    def observe(iterable, *unused, **unused_too):
        for index in iterable:
            frame = sys._getframe(1)
            assert frame.f_code.co_name == 'separate'
            if device.type == 'cuda':
                torch.cuda.synchronize()
            boundaries.append((time.perf_counter(), time.process_time()))
            if not args.no_states and index % args.state_every == 0:
                states.append(frame.f_locals['x'].detach().cpu().clone())
            yield index

    module.tqdm = observe
    calc_snr = fcp.calc_snr

    def observed_snr(*a, **k):
        value = calc_snr(*a, **k)
        snrs.append(value.detach().reshape(-1).tolist())
        return value

    fcp.calc_snr = observed_snr

    def finish(start):
        if device.type == 'cuda':
            torch.cuda.synchronize()
        end = (time.perf_counter(), time.process_time())
        marks = boundaries + [end]
        return dict(wall_seconds=end[0] - start[0], cpu_seconds=end[1] - start[1],
                    before_first_step_seconds=marks[0][0] - start[0],
                    step_seconds=[b[0] - a[0] for a, b in zip(marks[:-1], marks[1:])])

    arrays, trials = {}, []
    rss = RssPeak()
    rss_before = rss.now()
    rss.start()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    began = time.perf_counter()
    if args.mode == 'sequential':
        finals = []
        separate = sampler.separate

        def kept(*a, **k):
            out = separate(*a, **k)
            finals.append(out.detach().cpu().clone())
            return out

        sampler.separate = kept
        for trial, (seed, row) in enumerate(zip(args.seeds, rows)):
            boundaries.clear(), states.clear(), snrs.clear(), finals.clear()
            start = (time.perf_counter(), time.process_time())
            channel_one, likelihood = recipe.run(sampler, audios[row], args.speakers, device, seed)
            timing = finish(start)
            assert len(boundaries) == args.steps and len(finals) == 1
            if not args.no_states:
                arrays[f'states_{trial}'] = torch.stack(states + [finals[0].reshape(states[0].shape)]).numpy()
            arrays[f'channel_one_{trial}'] = channel_one
            trials.append(dict(seed=seed, observation=row, likelihood=likelihood, snr_calls=[s[0] for s in snrs],
                               channel_one_sha256=digest(channel_one.tobytes()),
                               virtual_sha256=digest(finals[0].numpy().tobytes()), **timing))
            print(f'trial {trial} seed {seed} {timing["wall_seconds"]:.1f}s snr {likelihood:.4f}', flush=True)
        group = None
    else:
        view = batched(sampler)
        sources = [torch.as_tensor(a.T.copy(), dtype=torch.float32, device=device).unsqueeze(0) for a in audios]
        lengths = [s.shape[-1] for s in sources]
        padded_length, = {1 << (n - 1).bit_length() for n in lengths}
        padded = torch.cat([torch.nn.functional.pad(s, (0, padded_length - n)) for s, n in zip(sources, lengths)])
        start = (time.perf_counter(), time.process_time())
        virtual = view.separate_trials(padded, args.speakers, device, args.seeds, rows, kernels=args.mode)
        group = finish(start)
        assert len(boundaries) == args.steps
        guided = list(snrs)
        final = virtual.detach().cpu().reshape(len(args.seeds) * args.speakers, padded_length)
        per_trial = lambda t, b: t[b * args.speakers:(b + 1) * args.speakers]
        projecting = time.perf_counter()
        for trial, (seed, row) in enumerate(zip(args.seeds, rows)):
            length = lengths[row]
            chosen = virtual[trial:trial + 1][..., :length].reshape(1, args.speakers, length)
            with torch.no_grad():
                _, images = fcp(chosen, sources[row])
                channel_one = images[0, :, 0, :].detach().cpu().numpy()
                likelihood = calc_snr(sources[row][0, 0], images[0, :, 0].sum(0)).item()
            assert np.isfinite(channel_one).all() and np.isfinite(likelihood)
            if not args.no_states:
                arrays[f'states_{trial}'] = torch.stack([per_trial(s, trial) for s in states] + [per_trial(final, trial)]).numpy()
            arrays[f'channel_one_{trial}'] = channel_one
            trials.append(dict(seed=seed, observation=row, likelihood=likelihood,
                               snr_calls=[s[0] for s in guided[trial::len(args.seeds)]] if args.mode == 'split'
                               else [s[trial] for s in guided],
                               channel_one_sha256=digest(channel_one.tobytes()),
                               virtual_sha256=digest(per_trial(final, trial).unsqueeze(0).numpy().tobytes())))
            print(f'trial {trial} seed {seed} snr {likelihood:.4f}', flush=True)
        group['projection_seconds'] = time.perf_counter() - projecting
        group['gates'] = view.last_gates
        print(f'{args.mode} batch of {len(args.seeds)}: {group["wall_seconds"]:.1f}s', flush=True)
    total = time.perf_counter() - began
    rss_peak = rss.finish()

    report = dict(mode=args.mode, variant=args.variant, device=str(device), torch=torch.__version__,
                  executable=sys.executable, threads=torch.get_num_threads(), affinity=sorted(os.sched_getaffinity(0)),
                  deterministic=torch.are_deterministic_algorithms_enabled(),
                  sampler=str(Path(module.__file__).resolve()), sampler_sha256=digest(Path(module.__file__).read_bytes()),
                  wrapper_sha256=digest((HERE / 'batched_sampler.py').read_bytes()),
                  mixtures=[dict(path=str(p), sha256=digest(p.read_bytes()), frames=len(a), channels=args.channels,
                                 pcm_sha256=digest(a.tobytes())) for p, a in zip(args.mixture, audios)],
                  speakers=args.speakers, steps=args.steps, official_settings_replaced=official,
                  initialized_filter_step=sampler.initialized_filter_step, ref_loss_max_step=sampler.ref_loss_max_step,
                  ref_loss_snr_threshold=sampler.ref_loss_snr_threshold if np.isfinite(sampler.ref_loss_snr_threshold) else None,
                  hop_length=fcp.hop_length, ref_loss_weight=sampler.ref_loss_weight, xi=sampler.xi,
                  iva_rescale=bool(sampler.warm_initialization_rescale), gradient_clip=sampler.treshold_on_grads,
                  sigma_min=sampler.diff_params.sigma_min, sigma_max=sampler.diff_params.sigma_max,
                  rho=sampler.diff_params.ro, churn=sampler.diff_params.Schurn,
                  gamma=float(sampler.diff_params.get_gamma(sampler.diff_params.create_schedule(args.steps))[0]),
                  model_load_seconds=loading, sampling_seconds=total,
                  rss_mib_before_sampling=rss_before, peak_rss_mib_during_sampling=rss_peak,
                  peak_rss_mib_process=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                  peak_cuda_allocated=torch.cuda.max_memory_allocated() if device.type == 'cuda' else None,
                  peak_cuda_reserved=torch.cuda.max_memory_reserved() if device.type == 'cuda' else None,
                  trials=trials, group=group)
    if not args.no_states:
        arrays['state_steps'] = np.asarray([i for i in range(args.steps) if i % args.state_every == 0] + [args.steps])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, report=json.dumps(report), **arrays)
    args.out.with_suffix('.json').write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps({k: report[k] for k in ('mode', 'variant', 'steps', 'sampling_seconds', 'rss_mib_before_sampling', 'peak_rss_mib_during_sampling',
                                             'peak_rss_mib_process', 'gamma')}), flush=True)


if __name__ == '__main__':
    main()
