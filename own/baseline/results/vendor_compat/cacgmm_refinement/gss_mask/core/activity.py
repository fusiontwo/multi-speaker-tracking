from dataclasses import dataclass
import logging
import numpy as np
from lhotse import CutSet
from typing import Callable, Dict, List, Optional, Set, Tuple
from lhotse.utils import add_durations, compute_num_samples


logging.basicConfig(
    format="%(asctime)s,%(msecs)d %(levelname)-8s [%(filename)s:%(lineno)d] %(message)s",
    datefmt="%Y-%m-%d:%H:%M:%S",
    level=logging.INFO,
)


@dataclass  # (hash=True)
class Activity:
    garbage_class: bool = False
    cuts: "CutSet" = None

    def __post_init__(self):
        self.activity = {}
        self.speaker_to_idx_map = {}
        for cut in self.cuts:
            self.speaker_to_idx_map[cut.recording_id] = {
                spk: idx
                for idx, spk in enumerate(
                    sorted(set(s.speaker for s in cut.supervisions))
                )
            }
        self.supervisions_index = self.cuts.index_supervisions()

    def speakers_audio_mask_new(
        self,
        min_speaker_dim: Optional[int] = None,
        speaker_to_idx_map: Optional[Dict[str, int]] = None,
        use_alignment_if_exists: Optional[str] = None,
    ) -> np.ndarray:
        """
        Return a matrix of per-speaker activity in a cut. The matrix shape is (num_speakers, num_samples),
        and its values are 0 for nonspeech **samples** and 1 for speech **samples** for each respective speaker.

        This is somewhat inspired by the TS-VAD setup: https://arxiv.org/abs/2005.07272

        :param min_speaker_dim: optional int, when specified it will enforce that the matrix shape is at least
            that value (useful for datasets like CHiME 6 where the number of speakers is always 4, but some cuts
            might have less speakers than that).
        :param speaker_to_idx_map: optional dict mapping speaker names (strings) to their global indices (ints).
            Useful when you want to preserve the order of the speakers (e.g. speaker XYZ is always mapped to index 2)
        :param use_alignment_if_exists: optional str, key for alignment type to use for generating the mask. If not
            exists, fall back on supervision time spans.
        """

        if speaker_to_idx_map is None:
            speaker_to_idx_map = {
                spk: idx
                for idx, spk in enumerate(
                    sorted(set(s.speaker for s in self.supervisions))
                )
            }
        num_speakers = len(speaker_to_idx_map)
        if min_speaker_dim is not None:
            num_speakers = min(min_speaker_dim, num_speakers)
        mask = np.zeros((num_speakers, self.num_samples))
        j = 0
        for supervision in self.supervisions:
            # logging.info(supervision.speaker)
            speaker_idx = speaker_to_idx_map[supervision.speaker]
            if (
                use_alignment_if_exists
                and supervision.alignment
                and use_alignment_if_exists in supervision.alignment
            ):

                for ali in supervision.alignment[use_alignment_if_exists]:
                    # logging.info(f"{ali.start},{ali.end}")
                    st = (
                        compute_num_samples(ali.start, self.sampling_rate)
                        if ali.start > 0
                        else 0
                    )
                    if ali.end < 0:
                        et = 0
                    elif ali.end < self.duration:
                        et = compute_num_samples(ali.end, self.sampling_rate)
                    else:
                        et = compute_num_samples(self.duration, self.sampling_rate)

                    # et = (
                    #     compute_num_samples(ali.end, self.sampling_rate)
                    #     if ali.end < self.duration and ali.end > 0
                    #     else compute_num_samples(self.duration, self.sampling_rate)
                    # )
                    mask[speaker_idx, st:et] = 1
                    # print(j, speaker_idx, st, et)
                j = j + 1
            else:
                st = (
                    compute_num_samples(supervision.start, self.sampling_rate)
                    if supervision.start > 0
                    else 0
                )
                et = (
                    compute_num_samples(supervision.end, self.sampling_rate)
                    if supervision.end < self.duration
                    else compute_num_samples(self.duration, self.sampling_rate)
                )
                mask[speaker_idx, st:et] = 1
        return mask

    def get_activity(self, session_id, start_time, duration):
        cut = self.cuts[session_id].truncate(
            offset=start_time,
            duration=duration,
            _supervisions_index=self.supervisions_index,
        )
        # print(session_id)
        # print(self.supervisions_index)
        # TODO
        # print(cut.supervisions)
        self.sampling_rate = 16000
        self.duration = duration
        self.num_samples = compute_num_samples(duration, self.sampling_rate)
        self.supervisions = cut.supervisions
        # import pdb; pdb.set_trace()
        activity_mask = self.speakers_audio_mask_new(
            speaker_to_idx_map=self.speaker_to_idx_map[session_id],
            use_alignment_if_exists="word",
        )
        # self.sampling_rate = 16000
        # self.num_samples = compute_num_samples(duration, self.sampling_rate)
        # activity_mask = self.speakers_audio_mask_new(speaker_to_idx_map=self.speaker_to_idx_map[session_id], use_alignment_if_exists='word')
        # logging.info(f"{self.supervisions}")
        # activity_mask = cut.speakers_audio_mask(speaker_to_idx_map=self.speaker_to_idx_map[session_id])
        # activity_mask = cut.speakers_audio_mask(speaker_to_idx_map=self.speaker_to_idx_map[session_id], use_alignment_if_exists='word')

        if self.garbage_class is False:
            activity_mask = np.r_[activity_mask, [np.zeros_like(activity_mask[0])]]
        elif self.garbage_class is True:
            activity_mask = np.r_[activity_mask, [np.ones_like(activity_mask[0])]]
        return activity_mask, self.speaker_to_idx_map[session_id]
