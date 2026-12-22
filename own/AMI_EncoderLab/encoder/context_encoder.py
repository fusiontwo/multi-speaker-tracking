# Copyright 2026 The HuggingFace Inc. team. Apache-2.0, see licenses/LICENSE-Apache-2.0.txt.
# Adapted from transformers 5.27.1 modeling_nemotron3_diarization.py.
# Changes: a single unpadded streaming step with zero right context and explicit traces.
"""과거 화자 캐시와 최근 음향 프레임을 현재 청크에 연결한다."""

import torch
from transformers.models.nemotron3_diarization.modeling_nemotron3_diarization import (
    Nemotron3DiarizationSpeakerCache as SpeakerCache,
)


class ContextEncoder:
    def __init__(self, model):
        self.config = model.config.streaming_config
        self.reset()

    def reset(self):
        self.cache = SpeakerCache(self.config)

    def join(self, current, trace):
        """공식 get_embeds는 유효한 AOSC와 FIFO만 반환한다. 첫 호출은 길이 0."""
        cache = self.cache
        previous = cache.get_embeds(current)
        memory_len, fifo_len = cache.num_cache_frames, cache.num_fifo_frames
        trace("context.aosc_read", previous, previous[:, :memory_len], "B,memory,512")
        trace(
            "context.fifo_read",
            previous,
            previous[:, memory_len : memory_len + fifo_len],
            "B,recent,512",
        )
        merged = torch.cat([previous, current], dim=1)
        trace("context.concat", current, merged, "[AOSC | FIFO | 3 current] · B,T,512")
        return merged

    def commit(self, merged, logits, silence, count, trace):
        """캐시 입력은 31층을 통과하기 전의 투영 벡터다. 전체 logits는 점수 산출에 쓴다."""
        cache = self.cache
        memory_len, fifo_len = cache.num_cache_frames, cache.num_fifo_frames
        if trace.enabled("context.pooled_scores"):
            pooled = cache._pool_probs(logits, None)
            trace("context.pooled_scores", logits, pooled, "sigmoid → average over 8 frames · B,T,8")
        # 공식 모델의 FIFO 이동, 점수 갱신, 화자별 압축 정책을 그대로 실행한다.
        cache.update(merged, logits, silence, count, mask=None, num_lookback_frames=0)
        memory_after, fifo_after = cache.num_cache_frames, cache.num_fifo_frames
        trace("context.fifo_write", merged, cache.fifo[:, :fifo_after], "B,recent,512")
        trace("context.aosc_write", merged, cache.embeds[:, :memory_after], "B,memory,512")
        trace("context.aosc_scores", logits, cache.probs[:, :memory_after], "B,memory,8")
        if trace.mode in ("context", "all"):
            trace.say(
                f"  FIFO {fifo_len} → {fifo_after} / {cache.fifo_length} | AOSC {memory_len} → {memory_after} / "
                f"{cache.speaker_cache_length} | compressed={cache.is_compressed}"
            )
        left = (memory_len + fifo_len) * cache.subsampling_factor
        right = left + count * cache.subsampling_factor
        return trace("context.current_logits", logits, logits[:, left:right], "current only · B,24,8")
