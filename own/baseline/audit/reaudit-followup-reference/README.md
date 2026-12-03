# Independent Community-1 reference audit

The new registry contains **490 distinct MSDWild few.val RTTM hashes** covering all **980 consumed A/B paths**. Its SHA-256 is `079332022904a03641cbd16c185726fefc8f54e38cf5d7c1b9d4205134b70658`. I did not implement or run the original baselines. I checked source objects, historical commits and existing scoring artifacts, and ran two targeted CPU rescores. The full acceptance run is reserved for the user. [Registry](reference_registry.json) · [Verification receipt](verification.json) · [Gate lookup receipt](lookup.json)

## MSDWild source and chronology

I fetched X-LANCE/MSDWILD commit `b9f97946f7001e86f643d893811fbded918407bc` from the authors' repository into a temporary Git object store. The 14,209 rows of `rttms/few.val.rttm` have Git blob `d51e74c991f4e905188fcdddcf8835b88ba90701` and SHA-256 `6f0bb145a42dbd7ce43397ba2bedabf32f8cc71e504dc1815d7fbdf197337942`. I grouped the original bytes by recording ID, preserving order and line endings. All 490 results equal both the corresponding rows of the author's `rttms/all.rttm` and the independently read Git blob at `visualization/rttm_per_file/<ID>.rttm`. Pyannote's published OriginalFew preparation also selects the few.val list and splits the author's all.rttm by recording. The registry covers annotation bytes. The precise UEM used to produce the Community-1 card score remains outside this finding. [Author's pinned split](https://github.com/X-LANCE/MSDWILD/blob/b9f97946f7001e86f643d893811fbded918407bc/rttms/few.val.rttm) · [Pyannote protocol](https://github.com/pyannote/datasets-pyannote/blob/df76b39ea5e15ac60f781eafa9e66feb0a7061b8/msdwild/database.yml) · [Pyannote splitter](https://github.com/pyannote/datasets-pyannote/blob/df76b39ea5e15ac60f781eafa9e66feb0a7061b8/msdwild/split_rttm.py)

| Local project evidence, 2026-11-26 KST | What it establishes |
|---|---|
| 00:53:42 · commit `07a09b42f` | The committed lock identifies the author revision, few.val SHA-256 and all 490 IDs. Preparation verifies that digest and splits by the second field. Community's scorer selects the manifest reference for each ID. The same commit's result ledger gives the target 22.8%, a blank observation and `NOT_EVALUATED`. |
| 01:53:44 · descendant `241d6e746` | The row still has a blank observation. |
| 02:27:52 · descendant `03904f9fa` | The ledger now records the earlier raw Community run's 23.427120566958877% score. The archived score file dates to 02:21:56. |
| 17:30:58 · descendant `67a2e1ae8` | The native benchmark driver verifies manifest reference hashes and binds its annotation loader to `truth/{uri}.rttm`. The A and B benchmark scores were written at 18:09:54 on Nov 26 and 00:40:25 on Nov 27. |

Thus the source and deterministic split were fixed before even the earlier Community score. As corroboration, all 490 materialized reference files predate the pin commit and the first retained raw hypothesis. Each A/B protocol points to the prepared files. For each installation I matched all 490 reconstructed hashes against the bytes at the consuming paths and the run's recording manifest. The protocol test list, UEM IDs, CSV IDs, prediction filenames and author roster agree exactly. Integrating the author turns inside each consumed UEM reproduces every CSV reference-time denominator to within **7.96 × 10⁻¹³ seconds**. [Historical Git blobs, ledger rows and run hashes](verification.json)

## RAMC exclusions

Both arms consumed the publisher-converter references for all 43 recordings. Their 25,370 rows include 2,358 labeled `G00000000`. For each recording, deleting only those rows reproduces the separate two-participant control byte for byte, leaving 23,012 rows. The participants-only proposal explicitly records that both candidate scores were already known and that the decision was withdrawn. The 2024 frame targets and the DiaPer tables support a two-participant interpretation for those evaluations. The Community-1 card gives 20.8% and links the corpus, but the verified materials do not identify its exact scoring reference. Consequently **zero publisher and zero participant-control hashes** were added. [Decision ledger](../../research_baseline/post_hoc_decisions.json) · [Earlier protocol evidence and its limits](../../evidence/inputs/ramc-official-reference-definition.json) · [Community-1 card](https://huggingface.co/pyannote/speaker-diarization-community-1/blob/3533c8cf8e369892e6b79ff1bf80f7b0286a54ee/README.md)

## Exact numerical checks

Both original installations produced the values below using the saved hypotheses, their own UEM, optimal-assignment DER, zero collar and overlap included. The stored column comes from each hash-verified official benchmark CSV. The rounding test is `abs(rescored − stored) <= 100 × 2 × segments × 0.001 / reference_seconds`. The card test requires each of the stored and rescored values to be within 0.10 percentage points. [A results](scores-A.json) · [B results](scores-B.json)

| Dataset | Stored DER % | Saved RTTM DER % | Absolute difference, pp | Rounding bound, pp | Card DER % | Numerical result in A and B |
|---|---:|---:|---:|---:|---:|---|
| MSDWild | 23.416192551066008 | 23.305003172918763 | 0.11118937814724461 | 0.07119992782864287 | 22.8 | Exceeds rounding bound and card tolerance |
| RAMC publisher | 20.633203235086746 | 20.634261357940492 | 0.0010581228537454024 | 0.08630956696738483 | 20.8 | Within rounding bound, exceeds card tolerance |

The same RAMC hypotheses score **20.84979652623882%** against the excluded participant-only references in both installations. Numerical agreement with the card does not establish how the publisher scored it. [Targeted scoring code](check_scores.py)

## Read-only verification

The unmodified gate's registry-loading block and pure lookup and comparison functions were exercised in isolation. Removing only the new registry's entries from the in-memory lookup yielded 0/490 recognized MSDWild references per arm. Including them yielded 490/490 per arm. Both lookups rejected every RAMC reference and every participant-only control. Four negative controls exercised a missing provenance record, an unadopted post-hoc record, a metric substitution and a one-byte file change. The two earlier registry hashes are recorded in the verification receipt. [Isolated lookup](check_lookup.py) · [Independent source and chronology checks](verify.py)

From the baseline root, the following commands check the issued registry against a fresh fetch of the exact author commit and reproduce the lookup receipt. An existing Git object store can be supplied to the first command with `--upstream PATH`.

```sh
python3 -IB audit/reaudit-followup-reference/verify.py
python3 -IB audit/reaudit-followup-reference/check_lookup.py
```
