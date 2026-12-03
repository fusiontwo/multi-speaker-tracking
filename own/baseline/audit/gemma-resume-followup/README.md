# Gemma 3n licence-day training CPU audit

The recipe and the live script in `.artifacts/outputs/phasecoder-llm-20261202/scripts` have SHA-256 `c99b34c34e4e535259915b65c131decd66dc122b0e823fcf31ecdd1b314312d7`. The synchronization checked the previous live hash against the manifest and the new bytes against the tested recipe before atomic replacement. The package manifest still needs the single replacement line recorded in [sync.json](sync.json).

Each new training run now commits its initial state and each completed optimizer step. The checkpoint contains the adapter and projector weights, AdamW state, next curriculum position, training plan, committed log offset, and Python, NumPy, PyTorch CPU and active-device CUDA RNG states. Training synchronizes the log, writes and synchronizes a sibling temporary checkpoint, atomically replaces resume.pt and synchronizes the directory. A directory lock excludes another trainer using the same output. On restart it trims any log tail beyond the committed byte offset. Completed checkpoints return immediately. Legacy incomplete checkpoints can continue with a warning that their missing RNG history limits reproducibility. Each commit temporarily needs room for both checkpoint generations.

The per-layer embedding stays outside the parent device transfer and is then registered with its CPU lookup wrapper. Validation moved the parent to the PyTorch meta device, exercised the CPU lookup, and compared wrapped and native CPU lookup values. This checks the transfer path without a CUDA allocation.

Run the offline audit from the baseline directory:

```bash
audit/gemma-resume-followup/run.sh
```

The fixture saves a randomly initialized six-layer Gemma3n and a local tokenizer, then uses the licence-day bf16 `from_pretrained` path, the real feature extractor, 188 audio and 188 spatial slots, LoRA dropout, AdamW and gradient accumulation. It reduces vocabulary to 1,024 entries and trains three steps in two stages on synthetic inputs. A real SIGKILL during a partial step-two checkpoint write leaves step one readable and a speculative step-two log row. Fresh-process recovery and a separate clean segmented run both match the uninterrupted losses, trainable tensors, AdamW state, RNG and final cursor exactly.

All 84 language LoRA tensors and all four projector tensors changed. All 212 frozen parameters and 18 audio buffers compared equal. The first update had nonzero gradients on 42 LoRA B tensors; subsequent updates also had them on all 42 A tensors. Fresh baseline and legacy-checkpoint SFT inference each reproduced the archived two-example tiny JSONL byte for byte. The audit hashed the original tiny directory before and after and wrote its temporary models and checkpoints only inside this audit directory.

The cgroup peak was 1,468,919,808 bytes under a 6 GiB cap with zero swap allowance, CPUs 8 and 9, and no OOM events. The CUDA RNG path, official-weight results and real-device peak memory remain unmeasured. The training allocator still caps CUDA at 11 GiB; the existing E4B estimate with CPU per-layer embeddings is 11.44 GiB, so hardware fit remains open. [Validation](validation.json)
