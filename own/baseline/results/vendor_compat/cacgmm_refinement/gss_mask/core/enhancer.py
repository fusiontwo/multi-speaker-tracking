import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import cupy as cp
import numpy as np
import torch
import time
import os
import soundfile as sf
from lhotse import CutSet, Recording, RecordingSet, SupervisionSegment, SupervisionSet
from lhotse.utils import add_durations, compute_num_samples
from torch.utils.data import DataLoader
import scipy.io as scio
from gss_mask.core import WPE, Beamformer
from gss_mask.core import Activity, GSS

from gss_mask.utils.data_utils import (
    GssDataset,
    activity_time_to_frequency,
    create_sampler,
    start_end_context_frames,
)

logging.basicConfig(
    format="%(asctime)s,%(msecs)d %(levelname)-8s [%(filename)s:%(lineno)d] %(message)s",
    datefmt="%Y-%m-%d:%H:%M:%S",
    level=logging.INFO,
)


def get_enhancer(
    cuts,
    context_duration=15,  # 15 seconds
    wpe=True,
    wpe_tabs=10,
    wpe_delay=2,
    wpe_iterations=3,
    wpe_psd_context=0,
    activity_garbage_class=True,
    stft_size=1024,
    stft_shift=256,
    stft_fading=True,
    bss_iterations=20,
    bss_iterations_post=1,
    bf_drop_context=True,
    postfilter=None,
):
    assert wpe is True or wpe is False, wpe
    assert len(cuts) > 0

    sampling_rate = cuts[0].recording.sampling_rate

    return Enhancer(
        context_duration=context_duration,
        wpe_block=(
            WPE(
                taps=wpe_tabs,
                delay=wpe_delay,
                iterations=wpe_iterations,
                psd_context=wpe_psd_context,
            )
            if wpe
            else None
        ),
        activity=Activity(
            garbage_class=activity_garbage_class,
            cuts=cuts,
        ),
        gss_block=GSS(
            iterations=bss_iterations,
            iterations_post=bss_iterations_post,
        ),
        bf_drop_context=bf_drop_context,
        bf_block=Beamformer(
            postfilter=postfilter,
        ),
        stft_size=stft_size,
        stft_shift=stft_shift,
        stft_fading=stft_fading,
        sampling_rate=sampling_rate,
    )


@dataclass
class Enhancer:
    """
    This class creates enhancement context (with speaker activity) for the sessions, and
    performs the enhancement.
    """

    wpe_block: WPE
    activity: Activity
    gss_block: GSS
    bf_block: Beamformer

    bf_drop_context: bool

    stft_size: int
    stft_shift: int
    stft_fading: bool

    context_duration: float  # e.g. 15
    sampling_rate: int

    def stft(self, x):
        from gss_mask.core.stft_module import stft

        return stft(
            x,
            size=self.stft_size,
            shift=self.stft_shift,
            fading=self.stft_fading,
        )

    def istft(self, X):
        from gss_mask.core.stft_module import istft

        return istft(
            X,
            size=self.stft_size,
            shift=self.stft_shift,
            fading=self.stft_fading,
        )

    def enhance_cuts(
        self,
        cuts,
        exp_dir,
        max_batch_duration=None,
        max_batch_cuts=None,
        num_buckets=2,
        num_workers=1,
        force_overwrite=False,
    ):
        """
        Enhance the given CutSet.
        """
        num_error = 0
        out_cuts = []  # list of enhanced cuts

        # Create the dataset, sampler, and data loader
        # logging.warning(f"activity {self.activity}")
        gss_dataset = GssDataset(
            context_duration=self.context_duration, activity=self.activity
        )
        gss_sampler = create_sampler(
            cuts,
            max_duration=max_batch_duration,
            max_cuts=max_batch_cuts,
            num_buckets=num_buckets,
        )
        dl = DataLoader(
            gss_dataset,
            sampler=gss_sampler,
            batch_size=None,
            num_workers=num_workers,
            persistent_workers=False,
        )

        def _save_worker(orig_cuts, masks, recording_id, speaker):
            out_dir = exp_dir / recording_id
            offset = 0
            for cut in orig_cuts:
                mask_save_path = Path(
                    f"{speaker}-{recording_id}-{int(100*cut.start):06d}_{int(100*cut.end):06d}_cgmm.mat"
                )
                if force_overwrite or not (out_dir / mask_save_path).exists():
                    try:
                        scio.savemat(
                            os.path.join(out_dir, mask_save_path), {"cgmm_mask": masks}
                        )
                    except:
                        logging.info(f"ERROR:{mask_save_path}")
                    offset = add_durations(
                        offset, cut.duration, sampling_rate=self.sampling_rate
                    )
                else:
                    logging.info(f"File {mask_save_path} already exists. Skipping.")

        futures = []
        total_processed = 0
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            for batch_idx, batch in enumerate(dl):
                batch = SimpleNamespace(**batch)
                if str(batch.speaker) == "1":
                    logging.info(
                        f"Processing batch {batch_idx+1} {batch.recording_id, batch.speaker}: "
                        f"{len(batch.orig_cuts)} segments = {batch.duration}s (total: {total_processed} segments)"
                    )
                    total_processed += len(batch.orig_cuts)
                    out_dir = exp_dir / batch.recording_id
                    out_dir.mkdir(parents=True, exist_ok=True)
                    file_exists = []
                    if not force_overwrite:
                        for cut in batch.orig_cuts:
                            save_path = Path(
                                f"{batch.speaker}-{batch.recording_id}-{int(100*cut.start):06d}_{int(100*cut.end):06d}_cgmm.mat"
                            )
                            file_exists.append((out_dir / save_path).exists())

                        if all(file_exists):
                            logging.info("All files already exist. Skipping.")
                            continue

                    num_chunks = 1
                    while True:
                        try:
                            is_r1 = False
                            # if "rockfall_1" in batch.recording_id:
                            #     is_r1 = True
                            # logging.info(
                            #     f"{batch.speaker}-{batch.recording_id}-{int(100*batch.orig_cuts[0].start):06d}_{int(100*batch.orig_cuts[0].end):06d}"
                            # )
                            # torch.save(
                            #     batch.activity,
                            #     f"{out_dir}/{batch.speaker}-{batch.recording_id}-{int(100*batch.orig_cuts[0].start):06d}_{int(100*batch.orig_cuts[0].end):06d}_activity.pt",
                            # )
                            masks = self.enhance_batch(
                                batch.audio,
                                batch.activity,
                                num_chunks=num_chunks,
                                left_context=batch.left_context,
                                right_context=batch.right_context,
                                is_r1=is_r1,
                            )
                            break
                        except cp.cuda.memory.OutOfMemoryError:
                            num_chunks = num_chunks + 1
                            logging.warning(
                                f"Out of memory error while processing the batch. Trying again with {num_chunks} chunks."
                            )
                        except Exception as e:
                            logging.error(f"Error enhancing batch: {e}")
                            num_error += 1
                            masks = None
                            break
                    # Save the enhanced cut to disk
                    futures.append(
                        executor.submit(
                            _save_worker,
                            batch.orig_cuts,
                            masks,
                            batch.recording_id,
                            batch.speaker,
                        )
                    )

    def enhance_batch(
        self,
        obs,
        activity,
        num_chunks=1,
        left_context=0,
        right_context=0,
        is_r1=False,
    ):
        activity_freq = activity_time_to_frequency(
            activity,
            stft_window_length=self.stft_size,
            stft_shift=self.stft_shift,
            stft_fading=self.stft_fading,
            stft_pad=True,
        )
        Obs = cp.asarray(obs)
        Obs = self.stft(Obs)
        if is_r1:
            Obs = Obs[[0, 1, 2, 3, 5, 6], :, :]
        D, T, F = Obs.shape
        chunk_size = int(np.ceil(F / num_chunks))
        masks_numpy = []
        for i in range(num_chunks):
            st = i * chunk_size
            en = min(F, (i + 1) * chunk_size)
            Obs_chunk = Obs[:, :, st:en]
            if self.wpe_block is not None:
                Obs_chunk = self.wpe_block(Obs_chunk)
            masks_chunk = self.gss_block(Obs_chunk, activity_freq)
            masks_numpy.append(cp.asnumpy(masks_chunk))
        masks_numpy = np.concatenate(masks_numpy, axis=-1)
        return masks_numpy
