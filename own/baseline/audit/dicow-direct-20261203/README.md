# Direct DiCoW v3.3 evaluation of the four unfinished rows

Both official reference manifests and their local audio are complete. The four rows have no whole-condition official A or B score. All commands below start in the baseline directory. The entry point uses the existing pinned artifact installation, including the absolute source paths embedded in the reference manifests.

| Dataset and cut type | Full roster | Oracle speaker items | Paper tcpWER, oracle / DiariZen | Historical modified-tree oracle / DiariZen coverage |
|---|---:|---:|---:|---:|
| NOTSOFAR-1 Small-SDM, MonoCut | 160 recordings, 16.667 audio h | 758 | 16.0 / 26.6 | 12/160 / 0/160 |
| Libri3Mix both, MixedCut | 3,000 mixtures, 7.502 audio h | 9,000 | 27.7 / 38.6 | 1,536/3,000 / 0/3,000 |

The condition IDs in table order are `dicow-a2a6e52b97f9fa67`, `dicow-c345fc3ce0ad1d38`, `dicow-4e412db5c1554a88` and `dicow-c89526e8f05b76e2`. These four sit outside the eight-condition model approval. This directory contains measurement tooling and CPU audit evidence. A successful future decode writes a measurement receipt under the artifact output directory. Formal A/B comparison, any odd-item launcher check, re-audit and changes to published status are separate work.

## Why the current wrapper stops

`tools/dicow_official_full.py` reads an attempt roster from each historical group before it calls the decoder. NSF oracle has 13 group directories, 12 with complete single-recording attempts and one empty directory. Libri3Mix both oracle has seven directories, six with complete 256-recording attempts. The NSF direct-diar historical directory is absent. Libri3Mix both direct-diar has an empty group and a zero-byte cutsets.json. Depending on the case, the wrapper indexes an empty roster list, skips the decode, or fails its completion/coverage gate. The delegated `--condition` branch also requires a completed attempt for every group and compares their concatenation with the reference. Completing these historical decodes would add no official reference input.

`direct.py` takes the whole pinned manifest in its original order. It verifies the 82 release-tree blobs against commit `4f100c039dd14e4a329afb9e5159eba70bd634aa`, the model files against `locks/hub.json`, and every unique source byte against the audited per-roster digest. It launches one release `src/main.py` with beam 5, CTC weight 0.2, evaluation batch size 2 and the release scorer's 5-second collar. A result requires a successful exit, one Metrics line, an exact one-to-one match of CSV sessions and expected sessions, and agreement between CSV totals, logged errors, length and tcpWER. Oracle and estimated-mask profiles use the same reference. The ASR process never reads a modified-tree group.

## Commands

CPU preflight for both rosters and both installations prints exact commands and model/input pins. Full CPU validation additionally resolves the release Hydra profiles, reads the local publisher inventories, rerenders the noisy mixtures, exercises the actual segment driver on samples and checks the score reader. The foreground sample on a complete NSF meeting can take several minutes on one CPU thread.

```bash
entry=audit/dicow-direct-20261203/direct.py
for side in a b; do
  for split in nsf libri3-both; do
    CUDA_VISIBLE_DEVICES='' python3 -B "$entry" check "$split" --installation "$side" || exit 1
  done
done
CUDA_VISIBLE_DEVICES='' python3 -B audit/dicow-direct-20261203/validate.py --datasets
CUDA_VISIBLE_DEVICES='' python3 -B audit/dicow-direct-20261203/validate.py
python3 -B audit/dicow-direct-20261203/resources.py
```

### Sequential batch service

The Dec 3 Libri3Mix both driver generated 3,000 RTTMs on each installation. The first ASR attempt stalled before the first evaluation batch because the PyTorch multiprocessing socket path was too long. Binding the same type of socket failed at 132 bytes and succeeded at 50 bytes using a private alias to the original scratch volume. The corrected invocation reused both verified driver receipts and made progress past the first ASR batches. The two invocation IDs are `c76c917f02c94129bee886b4e68bac43` and `651c6876a2f045e99dd02c224ff6dbbd`. [IPC control](ipc-control.json) · [Independent scorer](../dicow-direct-reaudit-20261203/README.md)

The queue starts **Libri3Mix both segments A, then B**, followed by that split's oracle A/B and estimated-mask A/B decodes. It then follows the same order for NSF. Each split has six stages for its four measurements across A/B. All 12 stages run serially. The standalone stage commands remain available through `direct.py`.

```bash
job=audit/dicow-direct-20261203/service.sh
"$job" plan                       # CPU only, byte budgets and current host memory
"$job" show                       # print the transient service command
python3 -B audit/dicow-direct-20261203/test_batch.py
"$job" run                        # operator start, requests GPU 0
```

`run` creates a transient **user** service with MemoryHigh=14 GiB, MemoryMax=16 GiB, MemorySwapMax=0, OOMPolicy=continue and Restart=no. The driver verifies the service cgroup limits before creating its ledger. The full process tree inherits the cap. The worker has higher OOM victim preference than the coordinator. An interrupted attempt without a validated success receipt requires an explicit retry. To follow an operator-started service use `journalctl --user -fu dicow-direct-20261203.service`. The launcher waits for completion.

- **Disk.** Output, child TMPDIR, mixed WAV and converter scratch share the artifact volume, which is also the RECOVER-16 capture volume on this host. The budget preserves 31,000,000,000 bytes for capture plus 11,000,000,000 bytes of other headroom. Each stage budgets twice its projected retained blocks plus 16 MiB telemetry and 64 MiB temporary for a driver or 256 MiB for a decode. The full-queue forecast sums outputs and uses the maximum sequential scratch allocation. Per-stage gates use current free bytes under both leases. During a stage the monitor stops its worker if free disk drops below the combined 42 GB floor.
- **Host RAM.** The preflight reads Linux MemAvailable. Start requires more than the 10 GiB host floor plus an 8 GiB allowance for segments or 6 GiB for a decoder. These allowances are estimates. The archived decode process family had a measured 2.5 GiB PSS and 5.0 GiB accountable memory. The NSF CPU driver sample reached 7.29 GiB RSS in one observation. A separate release dataset-loader check measured 766,780 KiB maximum child RSS. During execution the monitor reads both MemAvailable and cgroup memory.current and stops its worker at the host floor. [Loader measurement](cpu-loader-memory.txt)
- **GPU.** Only a runnable stage requests the two exclusive file locks, large then second. After acquiring both, it checks the chosen GPU for compute clients and at least 14 GiB free for a driver or 13 GiB for a decoder. It pins the selected UUID and verifies a single visible CUDA device using that stage's interpreter. NSF segment stages use the expandable-segments allocator seen on the same-audio batch-32 control. Converter time is recorded separately from GPU process time. The batch holds the leases through conversion and receipt validation.
- **Failures and resume.** An OOM, failed cut, bad roster or inconsistent score produces a failed stage. A per-cut failure in a running driver stops that worker at the next sample. An unsuccessful driver blocks its matching estimated-mask decode. Other stages continue. Starting the same command again revalidates the latest valid successful attempt, including commands, mask provenance, coverage and error totals. Resource deferrals before attempt creation can be reconsidered on the next run. Any unsuccessful or interrupted attempt with no valid success for that stage is preserved. After diagnosing it, explicitly authorize one new numbered attempt, for example `"$job" run --retry libri3-both/segments/a`. A single coordinator lock and exclusive attempt directories protect existing results.
- **Evidence.** Each invocation creates a unique `.artifacts/outputs/dicow-direct-20261203/batch-*/` ledger with plan.json, events.jsonl and summary.json. Stage directories retain logs, raw sampled resource readings, telemetry.json, failure.json on handled failure, and result.json on success. Whole-batch wall hours include queue and validation time. GPU process hours measure exclusive GPU command wall time, including startup/scoring. The sampled board utilization integral is reported separately. Sampled peaks cover total board MiB and service cgroup bytes, with approximately five seconds between samples. Kernel cgroup OOM deltas and minimum available host RAM/disk accompany the stage totals. A service-wide abrupt kill can leave only a start event, samples and an incomplete attempt.

The saved CPU plan saw 105.86 GB free and 39.53 GB host RAM available. All 12 stage budgets fit. The retained-plus-temporary full forecast including reserves was 43.19 GB. CPU integration tests exercised both locks, an OOM failure, continuation, dependency blocking, successful resume, explicit retry, preserved receipts, stale-mask rejection and early termination on a swallowed driver error. The equivalent unit passed offline systemd verification. Actual GPU availability and runtime peaks will be measured on operator start. [Plan](batch-plan.json) · [CPU tests](batch-tests.txt) · [Unit verification](service-check.json)

Both installed release dataset loaders independently returned all 160 and 3,000 cuts in the pinned order and indexed 758 and 9,000 oracle speaker items. The CPU negative control also rejected the archived one-meeting score against the full NSF roster. [Release loader results](dataset-rosters.json)

The first driver attempt is `segments-1`. Its successful result binds the side, split, reference, tree, tool, model revisions, RTTM digests and converted cut set. A diarization-conditioned decode rechecks these before creating its output directory. After a failed driver, increment `--segment-attempt` on both the driver and its dependent decode. After a failed decode, increment `--attempt` on that decode only. For example, to reuse side B's successful first NSF driver for a second decode attempt, run `python3 -B "$entry" diar nsf --installation b --segment-attempt 1 --attempt 2`. Failed attempts keep their logs.

## Segment driver and local inputs

- No passed whole-condition official segment-driver record exists on either side for either split. Existing predicted/aligned masks and the independent NSF benchmark RTTMs have different provenance. The default estimated-mask paths in the release YAML are also absent for both targets. The two release steps are `utils/diarizen_diar.py` and `utils/prepare_diar_cutset_from_rttm_dir.py`. Each side consumes its own output. The release driver catches per-cut exceptions and can exit zero after logging a failure. The entry point checks that log, every expected nonempty RTTM, the full ordered cut/session IDs and the presence of a decoded speaker on each converted cut.
- For NSF, each input is the full local `ch0.wav`. The driver names RTTMs by the prefixed recording ID, while the cut ID has a final cut index. Many audio files share the basename `ch0.wav`. The converter rewrites the RTTM recording field from the unique output filename. All 160 source hashes match the pinned NSF audio inventory.
- For Libri3Mix both, the reference is the noisy four-track mixture (three gain-adjusted speech tracks plus WHAM! noise). The driver renders one temporary WAV at a time and names the RTTM by the mixture cut ID. All 4,095 unique source files are present. The validation compares each rendered WAV with the saved full-mixture digest and the mixture ID set with the pinned publisher CSV. The release diarization profile lists an external-enrollment filename for this row. The direct command supplies the actual converted predicted cut set explicitly, following the established direct-label evaluation. `DataArguments.use_enrollments` defaults to false for DiCoW v3.3. The label-alignment step in `scripts/diarize.sh` serves external enrollment for SE-DiCoW.
- The local offline cache supplies the v1 DiariZen segmentation model at `6285693d` and the WeSpeaker embedding at `837717dd`. A and B use their existing DiariZen environments, Lhotse 1.28 overlays and the locked torch 2.8 checkpoint-type allowlist. The driver environments share hardlinked dependencies. The ASR environments each use the official torch 2.7.0 installation. On this 16 GB board, earlier batch-32 AMI drivers logged per-cut memory failures and succeeded on fresh attempts with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. GPU memory behavior for full NSF and noisy Libri3Mix is unmeasured. The separate batch-32 NSF timing control also used that allocator. On a logged memory failure, a fresh NSF driver attempt can use `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 -B "$entry" segments nsf --installation a --segment-attempt 2`. Use that same segment attempt for the dependent decode. The checkpoint batch size is 32 throughout. [Existing driver and allocator evidence](../../research_baseline/BASELINE_CARDS.md)

## Target provenance

Table 1 of the locally pinned paper gives **18.6** for DiCoW v3.3, AMI SDM, DiariZen diarization, tcpWER with a 5-second collar. The pinned model card's Performance Snapshot gives **18.7** for that cell. The source PDF SHA-256 is `66a087340d88c7515134590907fa38d08dcd25a0e10b3f46e784b79fd3ef5041`. The card SHA-256 is `89273d11872afea90761526312bb3cf35d71ca2f05bc73bd34a8c789276a4e21`. The two sources do not provide raw counts explaining the discrepancy. [Paper, Table 1](https://arxiv.org/abs/2601.19194v1) · [Checkpoint card at c34b64d9](https://huggingface.co/BUT-FIT/DiCoW_v3_3/blob/c34b64d9a9c5148c65fd355bb188d60343a6b44f/README.md)

The original target registration in commit `c442a2b1d` on November 26 already used 18.6. The direct-label full comparison was recorded November 27 in `c090a95cb`. The later post-hoc disclosure concerns label handling. The measured official A/B value 18.581363 has absolute gaps of 0.018637 and 0.118637 percentage points against the paper and card, respectively. Only the paper comparison falls within the registered 0.10-point tolerance. The eight-process control was 18.582476. [Target evidence](../../evidence/inputs/dicow-published-targets.json) · [Launcher evidence](../../evidence/inputs/dicow-launcher-batch-dicow-ami-sdm-diar-direct-ctc-native.json)

## Runtime and storage

The target full GPU runs are outstanding. The table gives planning estimates for **one installation**, derived from the archived measurements below. Retained sizes use allocated filesystem blocks. They exclude existing inputs/environments, failed attempts and optional launcher checks.

| Full condition | Estimated decode | Additional estimated driver | Estimated new retained output |
|---|---:|---:|---:|
| NSF oracle | 3.57 h | — | 26.7 MiB |
| NSF DiariZen | 3.66 h | 25 min | 29.7 MiB |
| Libri3Mix both oracle | 1.81 h | — | 49.7 MiB |
| Libri3Mix both DiariZen | 1.33 h | 3.2 min | 65.9 MiB |

All four total about **10.8 h and 172 MiB per installation**, or **21.7 serial h and 344 MiB for A+B**. The largest uncertainty is extrapolating a single NSF meeting across 160 meetings and the diarizer's eventual speaker count. The segment converter also temporarily writes concatenated RTTM text. Full-target peak host RAM, VRAM and temporary disk use require a real run. The existing source audio occupies 1,920,053,440 bytes for NSF and 1,178,687,491 bytes for the unique noisy-mixture source files.

| Measured control | Time | Retained allocated space |
|---|---:|---:|
| Official NSF oracle pilot, first meeting, 4 speaker items | Trainer 64.8998 s | 304 KiB, including pilot reference |
| NSF v1 batch-32 diarization, same 160 recordings, separate runner | sum of per-recording GPU wall times 1,501.8 s / 1,511.1 s A/B | 2.48 MiB each |
| Official Libri3Mix clean oracle, 3,000 mixtures / 9,000 items | 6,512.0 s / 6,488.5 s elapsed | 49.72 MiB each |
| Official Libri3Mix clean DiariZen, 3,000 mixtures / 6,188 items | 4,902.0 s / 4,893.2 s elapsed | 49.65 MiB each |
| Official Libri2Mix both segment driver, 3,000 noisy mixtures | 192.2 s / 191.8 s through conversion | 16.17 / 16.21 MiB |

NSF decode time scales the pilot's 1,453.53 speaker-seconds to the reference's 288,172 or the historical predicted mask's 294,937 speaker-seconds. The NSF storage estimate uses the WER files from 12 historical meetings. Libri3Mix oracle has the same 9,000 speaker items as the clean control. Its estimated-mask decode scales the clean control to the historical 6,034 items. The actual direct driver determines that count. The historical sampler recorded up to 13,352 MiB total board usage during the Libri2Mix both oracle A interval. This is a sampled board reading on a comparable decode. At 00:26 KST the output filesystem had 98.6 GiB free and /dev/shm had 12.9 GiB free. [Resource measurements and projections](resources.json)

Each future completed stage records elapsed process seconds after acquiring its leases, the retained output bytes before writing the final receipt, and the allocator environment. Each decode also records the official Trainer runtime and the checksums of its log and per-session CSV. [Entry point](direct.py) · [CPU validation evidence](validation.json)
