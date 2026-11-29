# Overnight report: official baseline reproduction (2026-11-29)

One page to check in the morning. The generated part below is rebuilt from the files of record by `python3 tools/morning_report.py`.
The hand-written part names what each claim rests on. Evidence per model (commit, checkpoint SHA-256, official vs actual command, code
changes, data and scorer) is in `audit/EVIDENCE_BY_MODEL.md`.

## Status (generated)

<!-- generated:start -->
_Generated 2026-11-29 13:37 KST by `python3 tools/morning_report.py` from master_evaluation.csv, evidence/free-scope-20261128.csv, evidence/status-levels-by-model.csv, audit/REAUDIT.json, research_baseline/BASELINES_FROZEN.json and the GPU queue logs._

**Strict PASS: 20 / 149 conditions; 20 / 81 in the zero-cost official scope.** **BASELINE READY: 3 model(s)**: pyannote Community-1, Dixtral, DiariZen s80-md / v2.

| model | READY | approval basis (computed) | re-audit | frozen | PASS | PROVISIONAL | MISMATCH | other non-pass |
|---|---|---|---|---|---:|---:|---:|---|
| pyannote Community-1 | **yes** | approved scope 6 conditions: 6 PASS; independent re-audit: VERIFIED | VERIFIED 2026-11-29 02:21 | ready | 6 | 0 | 1 | BLOCKED_ACCESS 4, PROTOCOL_UNVERIFIED 1 |
| Dixtral | **yes** | approved scope 3 conditions: 3 PASS; independent re-audit: VERIFIED | VERIFIED 2026-11-29 02:28 | ready | 3 | 0 | 2 | BLOCKED_ACCESS 1, BLOCKED_ASSET 3, PROTOCOL_UNVERIFIED 1 |
| DiariZen s80-md / v2 | **yes** | approved scope 10 conditions: 10 PASS; independent re-audit: VERIFIED | VERIFIED 2026-11-29 13:13 | ready | 10 | 0 | 2 | BLOCKED_ACCESS 2, PROTOCOL_UNVERIFIED 2 |
| DiCoW v3.3 | no | approved scope 8 conditions: 1 PASS, 7 PROVISIONAL; independent re-audit: pending | –  | – | 1 | 14 | 0 | NOT_STARTED 2, PARTIAL 3 |
| Nemotron 3 | no | approved scope 8 conditions: 4 MISMATCH, 4 PROVISIONAL; independent re-audit: pending | –  | – | 0 | 11 | 9 | BLOCKED_ACCESS 8, PROTOCOL_UNVERIFIED 4 |
| LS-EEND | no | approved scope 0 conditions: none; independent re-audit: pending; scope problems: no approved scope | –  | – | 0 | 0 | 4 | BLOCKED_ACCESS 5, BLOCKED_ASSET 8 |
| SPATEX | no | approved scope 0 conditions: none; independent re-audit: pending; scope problems: no approved scope | –  | – | 0 | 0 | 0 | BLOCKED_ASSET 12 |
| PhaseCoder | no | approved scope 0 conditions: none; independent re-audit: pending; scope problems: no approved scope | –  | – | 0 | 0 | 0 | BLOCKED_ASSET 7 |

### Every condition of the zero-cost scope (81) and the independent-reproduction set (6): paper / A / B / verdict

| model | dataset | condition | metric | paper | A | B | A−paper | B−paper | status |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| community | AMI test | sdm | DER_percent | 19.9 | 19.909 | 19.909 | 0.009 | 0.009 | PASS |
| community | AMI test | ihm | DER_percent | 17.0 | 17.049 | 17.049 | 0.049 | 0.049 | PASS |
| community | AISHELL-4 test | microphone 1, collar 0, overla | DER_percent | 11.7 | 11.691 | 11.691 | -0.009 | -0.009 | PASS |
| community | AliMeeting test channel 1 | collar 0, overlap included | DER_percent | 20.3 | 20.321 | 20.321 | 0.021 | 0.021 | PASS |
| community | VoxConverse v0.3 test | collar 0, overlap included | DER_percent | 11.2 | 11.143 | 11.143 | -0.057 | -0.057 | PASS |
| community | MSDWild few.val | collar 0, overlap included | DER_percent | 22.8 | 23.416 | 23.416 | 0.616 | 0.616 | MISMATCH |
| community | RAMC test | collar 0, overlap included | DER_percent | 20.8 | 20.633 | 20.633 | -0.167 | -0.167 | PROTOCOL_UNVERIFIED |
| community | AVA-AVD test | collar 0, overlap included | DER_percent | 44.6 | 44.611 | 44.611 | 0.011 | 0.011 | PASS |
| community | Ego4D dev | collar 0, overlap included | DER_percent | 46.8 | – | – | – | – | BLOCKED_ACCESS |
| nemotron | AliMeeting Test Near | 30.4 s | DER_percent | 6.4 | 6.410 | – | 0.010 | – | MISMATCH |
| nemotron | AliMeeting Test Near | 30.4 s | SCA_percent | 90.0 | 95.000 | – | 5.000 | – | MISMATCH |
| nemotron | AliMeeting Test Near | 30.4 s | speaker_count_MA | 0.1 | 0.050 | – | -0.050 | – | MISMATCH |
| nemotron | AliMeeting Test Near | 1.04 s | DER_percent | 6.59 | 6.580 | 6.596 | -0.010 | 0.006 | PROVISIONAL |
| nemotron | AliMeeting Test Near | 1.04 s | SCA_percent | 85.0 | 85.000 | 85.000 | 0.000 | 0.000 | PROVISIONAL |
| nemotron | AliMeeting Test Near | 1.04 s | speaker_count_MA | 0.15 | 0.150 | 0.150 | 0.000 | 0.000 | PROVISIONAL |
| nemotron | AliMeeting Test Near | 0.64 s | DER_percent | 6.74 | 6.738 | 6.717 | -0.002 | -0.023 | PROVISIONAL |
| nemotron | AliMeeting Test Near | 0.64 s | SCA_percent | 85.0 | 85.000 | 85.000 | 0.000 | 0.000 | PROVISIONAL |
| nemotron | AliMeeting Test Near | 0.64 s | speaker_count_MA | 0.15 | 0.150 | 0.150 | 0.000 | 0.000 | PROVISIONAL |
| nemotron | AliMeeting Test Near | 0.32 s | DER_percent | 7.19 | 7.209 | 7.213 | 0.019 | 0.023 | PROVISIONAL |
| nemotron | AliMeeting Test Near | 0.32 s | SCA_percent | 80.0 | 80.000 | 80.000 | 0.000 | 0.000 | PROVISIONAL |
| nemotron | AliMeeting Test Near | 0.32 s | speaker_count_MA | 0.2 | 0.200 | 0.200 | 0.000 | 0.000 | PROVISIONAL |
| nemotron | AliMeeting Test Far | 30.4 s | DER_percent | 10.47 | 10.473 | 10.485 | 0.003 | 0.015 | PROVISIONAL |
| nemotron | AliMeeting Test Far | 30.4 s | SCA_percent | 100.0 | 100.000 | 100.000 | 0.000 | 0.000 | PROVISIONAL |
| nemotron | AliMeeting Test Far | 30.4 s | speaker_count_MA | 0.0 | 0.000 | 0.000 | 0.000 | 0.000 | PROVISIONAL |
| nemotron | AliMeeting Test Far | 1.04 s | DER_percent | 10.8 | 10.821 | 10.838 | 0.021 | 0.038 | PROVISIONAL |
| nemotron | AliMeeting Test Far | 1.04 s | SCA_percent | 95.0 | 95.000 | 95.000 | 0.000 | 0.000 | PROVISIONAL |
| nemotron | AliMeeting Test Far | 1.04 s | speaker_count_MA | 0.05 | 0.050 | 0.050 | 0.000 | 0.000 | PROVISIONAL |
| nemotron | AliMeeting Test Far | 0.64 s | DER_percent | 11.03 | 11.020 | 11.039 | -0.010 | 0.009 | MISMATCH |
| nemotron | AliMeeting Test Far | 0.64 s | SCA_percent | 85.0 | 85.000 | 90.000 | 0.000 | 5.000 | MISMATCH |
| nemotron | AliMeeting Test Far | 0.64 s | speaker_count_MA | 0.15 | 0.150 | 0.100 | 0.000 | -0.050 | MISMATCH |
| nemotron | AliMeeting Test Far | 0.32 s | DER_percent | 11.6 | 11.639 | 11.628 | 0.039 | 0.028 | PROVISIONAL |
| nemotron | AliMeeting Test Far | 0.32 s | SCA_percent | 85.0 | 85.000 | 85.000 | 0.000 | 0.000 | PROVISIONAL |
| nemotron | AliMeeting Test Far | 0.32 s | speaker_count_MA | 0.15 | 0.150 | 0.150 | 0.000 | 0.000 | PROVISIONAL |
| nemotron | AMI Test MHM | 30.4 s | DER_percent | 9.25 | 9.200 | 9.241 | -0.050 | -0.009 | PROVISIONAL |
| nemotron | AMI Test MHM | 30.4 s | SCA_percent | 87.5 | 87.500 | 87.500 | 0.000 | 0.000 | PROVISIONAL |
| nemotron | AMI Test MHM | 30.4 s | speaker_count_MA | 0.125 | 0.125 | 0.125 | 0.000 | 0.000 | PROVISIONAL |
| nemotron | AMI Test MHM | 1.04 s | DER_percent | 9.48 | 9.510 | 9.487 | 0.030 | 0.007 | PROVISIONAL |
| nemotron | AMI Test MHM | 1.04 s | SCA_percent | 81.25 | 81.250 | 81.250 | 0.000 | 0.000 | PROVISIONAL |
| nemotron | AMI Test MHM | 1.04 s | speaker_count_MA | 0.1875 | 0.188 | 0.188 | 0.000 | 0.000 | PROVISIONAL |
| nemotron | AMI Test MHM | 0.64 s | DER_percent | 9.62 | 9.690 | 9.608 | 0.070 | -0.012 | PROVISIONAL |
| nemotron | AMI Test MHM | 0.64 s | SCA_percent | 81.25 | 81.250 | 81.250 | 0.000 | 0.000 | PROVISIONAL |
| nemotron | AMI Test MHM | 0.64 s | speaker_count_MA | 0.1875 | 0.188 | 0.188 | 0.000 | 0.000 | PROVISIONAL |
| nemotron | AMI Test MHM | 0.32 s | DER_percent | 10.05 | 10.015 | 10.045 | -0.035 | -0.005 | PROVISIONAL |
| nemotron | AMI Test MHM | 0.32 s | SCA_percent | 81.25 | 81.250 | 81.250 | 0.000 | 0.000 | PROVISIONAL |
| nemotron | AMI Test MHM | 0.32 s | speaker_count_MA | 0.1875 | 0.188 | 0.188 | 0.000 | 0.000 | PROVISIONAL |
| nemotron | AMI Test SDM | 30.4 s | DER_percent | 11.14 | 11.110 | 11.128 | -0.030 | -0.012 | PROVISIONAL |
| nemotron | AMI Test SDM | 30.4 s | SCA_percent | 87.5 | 87.500 | 87.500 | 0.000 | 0.000 | PROVISIONAL |
| nemotron | AMI Test SDM | 30.4 s | speaker_count_MA | 0.125 | 0.125 | 0.125 | 0.000 | 0.000 | PROVISIONAL |
| nemotron | AMI Test SDM | 1.04 s | DER_percent | 12.8 | 12.815 | 12.697 | 0.015 | -0.103 | MISMATCH |
| nemotron | AMI Test SDM | 1.04 s | SCA_percent | 87.5 | 87.500 | 87.500 | 0.000 | 0.000 | MISMATCH |
| nemotron | AMI Test SDM | 1.04 s | speaker_count_MA | 0.125 | 0.125 | 0.125 | 0.000 | 0.000 | MISMATCH |
| nemotron | AMI Test SDM | 0.64 s | DER_percent | 13.06 | 13.176 | – | 0.116 | – | MISMATCH |
| nemotron | AMI Test SDM | 0.64 s | SCA_percent | 87.5 | 87.500 | – | 0.000 | – | MISMATCH |
| nemotron | AMI Test SDM | 0.64 s | speaker_count_MA | 0.125 | 0.125 | – | 0.000 | – | MISMATCH |
| nemotron | AMI Test SDM | 0.32 s | DER_percent | 12.95 | 13.392 | – | 0.442 | – | MISMATCH |
| nemotron | AMI Test SDM | 0.32 s | SCA_percent | 87.5 | 87.500 | – | 0.000 | – | MISMATCH |
| nemotron | AMI Test SDM | 0.32 s | speaker_count_MA | 0.125 | 0.125 | – | 0.000 | – | MISMATCH |
| nemotron | NOTSOFAR1 MHM | 30.4 s | DER_percent | 6.77 | 6.842 | 6.842 | 0.072 | 0.072 | PROTOCOL_UNVERIFIED |
| nemotron | NOTSOFAR1 MHM | 30.4 s | SCA_percent | 93.75 | 93.750 | 93.750 | 0.000 | 0.000 | PROTOCOL_UNVERIFIED |
| nemotron | NOTSOFAR1 MHM | 30.4 s | speaker_count_MA | 0.0625 | 0.062 | 0.062 | 0.000 | 0.000 | PROTOCOL_UNVERIFIED |
| nemotron | NOTSOFAR1 MHM | 30.4 s | DER_3_4_spk_perc | 5.25 | 5.311 | 5.311 | 0.061 | 0.061 | PROTOCOL_UNVERIFIED |
| nemotron | NOTSOFAR1 MHM | 30.4 s | DER_5_7_spk_perc | 7.86 | 7.952 | 7.952 | 0.092 | 0.092 | PROTOCOL_UNVERIFIED |
| nemotron | NOTSOFAR1 MHM | 1.04 s | DER_percent | 7.7 | 7.623 | 7.623 | -0.077 | -0.077 | PROTOCOL_UNVERIFIED |
| nemotron | NOTSOFAR1 MHM | 1.04 s | SCA_percent | 79.37 | 78.750 | 78.750 | -0.620 | -0.620 | PROTOCOL_UNVERIFIED |
| nemotron | NOTSOFAR1 MHM | 1.04 s | speaker_count_MA | 0.2062 | 0.212 | 0.212 | 0.006 | 0.006 | PROTOCOL_UNVERIFIED |
| nemotron | NOTSOFAR1 MHM | 1.04 s | DER_3_4_spk_perc | 5.85 | 5.851 | 5.851 | 0.001 | 0.001 | PROTOCOL_UNVERIFIED |
| nemotron | NOTSOFAR1 MHM | 1.04 s | DER_5_7_spk_perc | 9.02 | 8.909 | 8.909 | -0.111 | -0.111 | PROTOCOL_UNVERIFIED |
| nemotron | NOTSOFAR1 MHM | 0.64 s | DER_percent | 7.99 | 8.097 | 8.097 | 0.107 | 0.107 | PROTOCOL_UNVERIFIED |
| nemotron | NOTSOFAR1 MHM | 0.64 s | SCA_percent | 79.37 | 80.000 | 80.000 | 0.630 | 0.630 | PROTOCOL_UNVERIFIED |
| nemotron | NOTSOFAR1 MHM | 0.64 s | speaker_count_MA | 0.2062 | 0.200 | 0.200 | -0.006 | -0.006 | PROTOCOL_UNVERIFIED |
| nemotron | NOTSOFAR1 MHM | 0.64 s | DER_3_4_spk_perc | 6.07 | 6.062 | 6.062 | -0.008 | -0.008 | PROTOCOL_UNVERIFIED |
| nemotron | NOTSOFAR1 MHM | 0.64 s | DER_5_7_spk_perc | 9.39 | 9.574 | 9.574 | 0.184 | 0.184 | PROTOCOL_UNVERIFIED |
| nemotron | NOTSOFAR1 MHM | 0.32 s | DER_percent | 8.65 | 8.700 | 8.700 | 0.050 | 0.050 | PROTOCOL_UNVERIFIED |
| nemotron | NOTSOFAR1 MHM | 0.32 s | SCA_percent | 74.38 | 77.500 | 77.500 | 3.120 | 3.120 | PROTOCOL_UNVERIFIED |
| nemotron | NOTSOFAR1 MHM | 0.32 s | speaker_count_MA | 0.2687 | 0.237 | 0.237 | -0.031 | -0.031 | PROTOCOL_UNVERIFIED |
| nemotron | NOTSOFAR1 MHM | 0.32 s | DER_3_4_spk_perc | 6.57 | 6.591 | 6.591 | 0.021 | 0.021 | PROTOCOL_UNVERIFIED |
| nemotron | NOTSOFAR1 MHM | 0.32 s | DER_5_7_spk_perc | 10.16 | 10.230 | 10.230 | 0.070 | 0.070 | PROTOCOL_UNVERIFIED |
| nemotron | NOTSOFAR1 SC | 30.4 s | DER_percent | 11.0 | 10.994 | 10.956 | -0.006 | -0.044 | MISMATCH |
| nemotron | NOTSOFAR1 SC | 30.4 s | SCA_percent | 78.12 | 80.625 | 79.375 | 2.505 | 1.255 | MISMATCH |
| nemotron | NOTSOFAR1 SC | 30.4 s | speaker_count_MA | 0.2188 | 0.194 | 0.206 | -0.025 | -0.013 | MISMATCH |
| nemotron | NOTSOFAR1 SC | 30.4 s | DER_3_4_spk_perc | 7.94 | 7.868 | 7.907 | -0.072 | -0.033 | MISMATCH |
| nemotron | NOTSOFAR1 SC | 30.4 s | DER_5_7_spk_perc | 13.21 | 13.263 | 13.169 | 0.053 | -0.041 | MISMATCH |
| nemotron | NOTSOFAR1 SC | 1.04 s | DER_percent | 12.77 | 12.895 | 12.748 | 0.125 | -0.022 | MISMATCH |
| nemotron | NOTSOFAR1 SC | 1.04 s | SCA_percent | 60.62 | 61.875 | 60.625 | 1.255 | 0.005 | MISMATCH |
| nemotron | NOTSOFAR1 SC | 1.04 s | speaker_count_MA | 0.4062 | 0.394 | 0.412 | -0.012 | 0.006 | MISMATCH |
| nemotron | NOTSOFAR1 SC | 1.04 s | DER_3_4_spk_perc | 8.96 | 8.935 | 8.964 | -0.025 | 0.004 | MISMATCH |
| nemotron | NOTSOFAR1 SC | 1.04 s | DER_5_7_spk_perc | 15.44 | 15.768 | 15.493 | 0.328 | 0.053 | MISMATCH |
| nemotron | NOTSOFAR1 SC | 0.64 s | DER_percent | 13.35 | 13.320 | 13.294 | -0.030 | -0.056 | MISMATCH |
| nemotron | NOTSOFAR1 SC | 0.64 s | SCA_percent | 55.0 | 56.250 | 55.000 | 1.250 | 0.000 | MISMATCH |
| nemotron | NOTSOFAR1 SC | 0.64 s | speaker_count_MA | 0.4625 | 0.456 | 0.463 | -0.006 | 0.000 | MISMATCH |
| nemotron | NOTSOFAR1 SC | 0.64 s | DER_3_4_spk_perc | 9.47 | 9.426 | 9.492 | -0.044 | 0.022 | MISMATCH |
| nemotron | NOTSOFAR1 SC | 0.64 s | DER_5_7_spk_perc | 16.16 | 16.146 | 16.052 | -0.014 | -0.108 | MISMATCH |
| nemotron | NOTSOFAR1 SC | 0.32 s | DER_percent | 14.53 | 14.406 | 14.377 | -0.124 | -0.153 | MISMATCH |
| nemotron | NOTSOFAR1 SC | 0.32 s | SCA_percent | 55.0 | 53.125 | 55.625 | -1.875 | 0.625 | MISMATCH |
| nemotron | NOTSOFAR1 SC | 0.32 s | speaker_count_MA | 0.4625 | 0.475 | 0.456 | 0.012 | -0.006 | MISMATCH |
| nemotron | NOTSOFAR1 SC | 0.32 s | DER_3_4_spk_perc | 10.28 | 10.277 | 10.225 | -0.003 | -0.055 | MISMATCH |
| nemotron | NOTSOFAR1 SC | 0.32 s | DER_5_7_spk_perc | 17.61 | 17.402 | 17.390 | -0.208 | -0.220 | MISMATCH |
| lseend | AMI eval | mixed headsets, 8 kHz, no medi | DER_percent | 20.76 | 21.213 | 21.213 | 0.453 | 0.453 | MISMATCH |
| lseend | AMI dev | mixed headsets, 8 kHz, no medi | DER_percent | 20.97 | 21.568 | 21.568 | 0.598 | 0.598 | MISMATCH |
| lseend | AMI test | mixed headsets, 8 kHz, oracle  | DER_percent | 16.66 | 17.597 | 17.597 | 0.937 | 0.937 | MISMATCH |
| lseend | AMI dev | mixed headsets, 8 kHz, oracle  | DER_percent | 16.74 | 17.922 | 17.922 | 1.182 | 1.182 | MISMATCH |
| diarizen | AMI SDM | WavLM Large 80%, 16 s, 2-speak | DER_percent | 14.0 | 13.987 | 13.987 | -0.013 | -0.013 | PASS |
| diarizen | AMI SDM | WavLM Large 80%, 16 s, 4-speak | DER_percent | 13.9 | 13.921 | 13.921 | 0.021 | 0.021 | PASS |
| diarizen | AliMeeting test | WavLM Large 80%, 16 s, 2-speak | DER_percent | 12.5 | 12.485 | 12.485 | -0.015 | -0.015 | PASS |
| diarizen | AliMeeting test | WavLM Large 80%, 16 s, 4-speak | DER_percent | 10.8 | 10.745 | 10.745 | -0.055 | -0.055 | PASS |
| diarizen | AISHELL-4 test | WavLM Large 80%, 16 s, 2-speak | DER_percent | 9.8 | 9.824 | 9.984 | 0.024 | 0.184 | MISMATCH |
| diarizen | AISHELL-4 test | WavLM Large 80%, 16 s, 4-speak | DER_percent | 10.1 | 10.011 | 9.906 | -0.089 | -0.194 | MISMATCH |
| diarizen | NOTSOFAR-1 SC | WavLM Large 80%, 16 s, 2-speak | DER_percent | 17.9 | 17.888 | 17.888 | -0.012 | -0.012 | PASS |
| diarizen | NOTSOFAR-1 SC | WavLM Large 80%, 16 s, 4-speak | DER_percent | 16.7 | 16.728 | 16.728 | 0.028 | 0.028 | PASS |
| diarizen | MSDWild few.val | WavLM Large 80%, 16 s, 2-speak | DER_percent | 15.6 | 15.580 | 15.580 | -0.020 | -0.020 | PASS |
| diarizen | MSDWild few.val | WavLM Large 80%, 16 s, 4-speak | DER_percent | 15.8 | 15.749 | 15.749 | -0.051 | -0.051 | PASS |
| diarizen | RAMC test | WavLM Large 80%, 16 s, 2-speak | DER_percent | 11.0 | 11.516 | 11.516 | 0.516 | 0.516 | PROTOCOL_UNVERIFIED |
| diarizen | RAMC test | WavLM Large 80%, 16 s, 4-speak | DER_percent | 11.0 | 11.474 | 11.474 | 0.474 | 0.474 | PROTOCOL_UNVERIFIED |
| diarizen | VoxConverse v0.3 test | WavLM Large 80%, 16 s, 2-speak | DER_percent | 9.2 | 9.187 | 9.187 | -0.013 | -0.013 | PASS |
| diarizen | VoxConverse v0.3 test | WavLM Large 80%, 16 s, 4-speak | DER_percent | 9.1 | 9.162 | 9.162 | 0.062 | 0.062 | PASS |
| spatex | LibriSpeech test-clean, 500  | 4ch fixed | reference_scale_ | 12.9 | 13.213 | 13.213 | 0.313 | 0.313 | BLOCKED_ASSET |
| spatex | LibriSpeech test-clean, 500  | 4ch fixed | delta_IPD_mean | 0.614 | 0.613 | 0.613 | -0.001 | -0.001 | BLOCKED_ASSET |
| spatex | LibriSpeech test-clean, 500  | 4ch fixed | delta_ITD_gccpha | 5.0 | 4.583 | 4.625 | -0.417 | -0.375 | BLOCKED_ASSET |
| spatex | LibriSpeech test-clean, 500  | 4ch fixed | Figure2_referenc | 12.898358666181563 | 13.214 | 13.213 | 0.315 | 0.315 | BLOCKED_ASSET |
| spatex | LibriSpeech test-clean, 500  | 4ch fixed | DOA_drift_deg | 2.1660718660569365 | 2.398 | 2.398 | 0.232 | 0.232 | BLOCKED_ASSET |
| spatex | LibriSpeech test-clean, 500  | 2–8 matched | reference_scale_ | 14.23 | 14.414 | 14.414 | 0.184 | 0.184 | BLOCKED_ASSET |
| spatex | LibriSpeech test-clean, 500  | 2–8 matched | reference_signal | 14.81 | 14.835 | 14.835 | 0.025 | 0.025 | BLOCKED_ASSET |
| spatex | LibriSpeech test-clean, 500  | 2–8 matched | pesq_nb | 3.41 | 3.403 | 3.403 | -0.007 | -0.007 | BLOCKED_ASSET |
| spatex | LibriSpeech test-clean, 500  | 2–8 matched | stoi | 0.891 | 0.896 | 0.896 | 0.005 | 0.005 | BLOCKED_ASSET |
| spatex | LibriSpeech test-clean, 500  | 2–8 matched | delta_IPD_mean | 0.615 | 0.621 | 0.621 | 0.006 | 0.006 | BLOCKED_ASSET |
| spatex | LibriSpeech test-clean, 500  | 2–8 matched | delta_ITD_gccpha | 6.0 | 6.647 | 6.665 | 0.647 | 0.665 | BLOCKED_ASSET |
| spatex | LibriSpeech test-clean, 500  | 2–8 matched | delta_ILD_mean | 0.165 | 0.166 | 0.166 | 0.001 | 0.001 | BLOCKED_ASSET |
| spatex | LibriSpeech test-clean, 500  | 2–8 matched | DOA_drift_deg | 2.871 | 2.561 | 2.561 | -0.310 | -0.310 | BLOCKED_ASSET |
| spatex | LibriSpeech test-clean, 500  | 2–8 matched | Pres_at_5_percen | 90.4 | 90.800 | 90.800 | 0.400 | 0.400 | BLOCKED_ASSET |
| spatex | LibriSpeech test-clean, 500  | 2–8 unmatched | reference_scale_ | 13.82 | 13.471 | – | -0.349 | – | BLOCKED_ASSET |
| spatex | LibriSpeech test-clean, 500  | 4ch fixed, absolute DOA cue er | reference_scale_ | 12.07420798420906 | 12.327 | 12.327 | 0.253 | 0.253 | BLOCKED_ASSET |
| spatex | LibriSpeech test-clean, 500  | 4ch fixed, absolute DOA cue er | DOA_drift_deg | 2.322438121799948 | 2.577 | 2.577 | 0.254 | 0.254 | BLOCKED_ASSET |
| spatex | LibriSpeech test-clean, 500  | 4ch fixed, absolute DOA cue er | reference_scale_ | 9.119324382901194 | – | 9.342 | – | 0.223 | BLOCKED_ASSET |
| spatex | LibriSpeech test-clean, 500  | 4ch fixed, absolute DOA cue er | DOA_drift_deg | 3.146717287802412 | – | 3.452 | – | 0.305 | BLOCKED_ASSET |
| spatex | LibriSpeech test-clean, 500  | 4ch fixed, absolute DOA cue er | reference_scale_ | 4.69989420068264 | – | 4.897 | – | 0.197 | BLOCKED_ASSET |
| spatex | LibriSpeech test-clean, 500  | 4ch fixed, absolute DOA cue er | DOA_drift_deg | 4.8867891719508325 | – | 5.218 | – | 0.331 | BLOCKED_ASSET |
| phasecoder | RSL2019 dev | 6M, development recordings | MAE_deg | 4.33 | – | – | – | – | BLOCKED_ASSET |
| phasecoder | RSL2019 dev | 6M, development recordings | Acc10_percent | 95.54 | – | – | – | – | BLOCKED_ASSET |
| phasecoder | RSL2019 test | 6M, 80 recordings | MAE_deg | 11.63 | – | – | – | – | BLOCKED_ASSET |
| phasecoder | RSL2019 test | 6M, 80 recordings | Acc10_percent | 82.31 | – | – | – | – | BLOCKED_ASSET |
| phasecoder | LOCATA dev+eval | 6M, NAO first 8, tasks 1+2 | MAE_deg | 7.44 | – | – | – | – | BLOCKED_ASSET |
| phasecoder | LOCATA dev+eval | 6M, NAO first 8, tasks 1+2 | Acc10_percent | 86.96 | – | – | – | – | BLOCKED_ASSET |
| phasecoder | LOCATA dev+eval | 6M, NAO first 8, task 3 | MAE_deg | 9.85 | – | – | – | – | BLOCKED_ASSET |
| dixtral | NSF-QA eval | far-field, QA fine-tuned, spea | ROUGE-L | 41.4 | 38.275 | – | -3.125 | – | PROTOCOL_UNVERIFIED |
| dixtral | LibriSpeechMix 1 speaker | Table 3, oracle diarization, t | cpWER_percent | 2.2 | 2.154 | 2.154 | -0.046 | -0.046 | PASS |
| dixtral | NOTSOFAR-1 Small-SDM | Table 3, oracle diarization, t | cpWER_percent | 24.3 | 25.677 | – | 1.377 | – | MISMATCH |
| dixtral | AMI SDM | Table 3, oracle diarization, t | cpWER_percent | 19.4 | 19.685 | – | 0.285 | – | MISMATCH |
| dixtral | LibriSpeechMix 2 speakers | Table 3, oracle diarization, t | cpWER_percent | 3.1 | 3.103 | 3.103 | 0.003 | 0.003 | PASS |
| dixtral | LibriSpeechMix 3 speakers | Table 3, oracle diarization, t | cpWER_percent | 5.6 | 5.604 | 5.604 | 0.004 | 0.004 | PASS |
| dicow | AMI SDM | oracle tcpWER, 5 s collar | tcpWER_percent | 14.5 | 14.430 | 14.430 | -0.070 | -0.070 | PROVISIONAL |
| dicow | AMI SDM | DiariZen tcpWER, 5 s collar | tcpWER_percent | 18.6 | 18.581 | 18.581 | -0.019 | -0.019 | PROVISIONAL |
| dicow | AMI IHM-mix | oracle tcpWER, 5 s collar | tcpWER_percent | 11.0 | 10.983 | 10.983 | -0.017 | -0.017 | PROVISIONAL |
| dicow | AMI IHM-mix | DiariZen tcpWER, 5 s collar | tcpWER_percent | 15.2 | 15.256 | 15.256 | 0.056 | 0.056 | PROVISIONAL |
| dicow | NOTSOFAR-1 Small-SDM | oracle tcpWER, 5 s collar | tcpWER_percent | 16.0 | – | – | – | – | PARTIAL |
| dicow | NOTSOFAR-1 Small-SDM | DiariZen tcpWER, 5 s collar | tcpWER_percent | 26.6 | – | – | – | – | NOT_STARTED |
| dicow | LibriSpeechMix 1 speaker | oracle tcpWER, 5 s collar | tcpWER_percent | 1.7 | 1.696 | 1.696 | -0.004 | -0.004 | PASS |
| dicow | LibriSpeechMix 1 speaker | DiariZen tcpWER, 5 s collar | tcpWER_percent | 1.8 | 1.773 | 1.773 | -0.027 | -0.027 | PROVISIONAL |
| dicow | LibriSpeechMix 2 speakers | oracle tcpWER, 5 s collar | tcpWER_percent | 2.1 | 2.144 | 2.144 | 0.044 | 0.044 | PROVISIONAL |
| dicow | LibriSpeechMix 2 speakers | DiariZen tcpWER, 5 s collar | tcpWER_percent | 3.1 | 3.089 | 3.089 | -0.011 | -0.011 | PROVISIONAL |
| dicow | LibriSpeechMix 3 speakers | oracle tcpWER, 5 s collar | tcpWER_percent | 3.3 | 3.293 | 3.293 | -0.007 | -0.007 | PROVISIONAL |
| dicow | LibriSpeechMix 3 speakers | DiariZen tcpWER, 5 s collar | tcpWER_percent | 21.7 | 21.705 | 21.705 | 0.005 | 0.005 | PROVISIONAL |
| dicow | Libri2Mix both | oracle tcpWER, 5 s collar | tcpWER_percent | 9.7 | 9.693 | 9.693 | -0.007 | -0.007 | PROVISIONAL |
| dicow | Libri2Mix both | DiariZen tcpWER, 5 s collar | tcpWER_percent | 9.7 | 9.674 | 9.674 | -0.026 | -0.026 | PROVISIONAL |
| dicow | Libri2Mix clean | oracle tcpWER, 5 s collar | tcpWER_percent | 3.8 | 3.758 | 3.758 | -0.042 | -0.042 | PROVISIONAL |
| dicow | Libri2Mix clean | DiariZen tcpWER, 5 s collar | tcpWER_percent | 3.5 | 3.452 | 3.452 | -0.048 | -0.048 | PROVISIONAL |
| dicow | Libri3Mix both | oracle tcpWER, 5 s collar | tcpWER_percent | 27.7 | – | – | – | – | PARTIAL |
| dicow | Libri3Mix both | DiariZen tcpWER, 5 s collar | tcpWER_percent | 38.6 | – | – | – | – | NOT_STARTED |
| dicow | Libri3Mix clean | oracle tcpWER, 5 s collar | tcpWER_percent | 16.0 | 16.032 | 16.032 | 0.032 | 0.032 | PROVISIONAL |
| dicow | Libri3Mix clean | DiariZen tcpWER, 5 s collar | tcpWER_percent | 31.6 | 31.564 | – | -0.036 | – | PARTIAL |

### GPU queue steps since 2026-11-28 23:28 (from the queue logs; wall time, steps share the GPU by leases)

| queue log | step | start | end | wall h | exit |
|---|---|---|---|---:|---|
| remediation-gpu-queue.log | score the finished DiCoW decodes | 11-28 23:28 | 11-28 23:28 | 0.01 | 0 |
| remediation-gpu-queue.log | dixtral launcher control | 11-28 23:28 | 11-28 23:30 | 0.03 | 1 |
| remediation-gpu-queue.log | nemotron allocator smoke cu13 | 11-28 23:30 | 11-28 23:30 | 0.00 | 1 |
| remediation-gpu-queue.log | nemotron allocator smoke cu12 | 11-28 23:30 | 11-28 23:30 | 0.01 | 0 |
| remediation-gpu-queue.log | nemotron controls | 11-28 23:30 | 11-28 23:32 | 0.02 | 0 |
| remediation-gpu-queue.log | nemotron feature equivalence | 11-28 23:32 | 11-28 23:58 | 0.45 | 0 |
| remediation-gpu-followup.log | dixtral launcher control | 11-28 23:33 | 11-29 01:59 | 2.44 | 0 |
| remediation-gpu-queue.log | nemotron representatives and card equivalence | 11-28 23:58 | 11-29 00:06 | 0.12 | 0 |
| remediation-gpu-queue.log | nemotron card runs | 11-29 00:06 | 11-29 01:05 | 0.99 | 0 |
| remediation-gpu-queue.log | spatex table default-batch cuda 1_4ch_fixed | 11-29 01:05 | 11-29 01:06 | 0.00 | stopped |
| remediation-gpu-rest.log | diarizen batch 32 | 11-29 01:06 | 11-29 11:49 | 10.72 | interrupted |
| remediation-gpu-followup.log | nemotron allocator smoke cu13 (repeat after the swap guard) | 11-29 01:59 | 11-29 01:59 | 0.00 | 1 |
| remediation-gpu-followup.log | tables | 11-29 01:59 | 11-29 02:00 | 0.02 | 0 |
| remediation-gpu-followup2.log | dixtral data-path records | 11-29 01:59 | 11-29 01:59 | 0.00 | 0 |
| remediation-gpu-followup2.log | dixtral tables | 11-29 01:59 | 11-29 02:01 | 0.03 | 0 |
| remediation-gpu-followup2.log | dixtral new-inference check | 11-29 02:01 | 11-29 02:01 | 0.01 | 0 |
| remediation-gpu-followup2.log | dicow official a lsmix-1 oracle | 11-29 02:01 | 11-29 02:37 | 0.60 | 0 |
| remediation-gpu-followup2.log | tables | 11-29 02:37 | 11-29 02:38 | 0.02 | 0 |
| remediation-gpu-rest.log | diarizen batch 32 | 11-29 11:49 | 11-29 11:49 | 0.00 | 1 |
| remediation-gpu-rest.log | dicow official a dicow-ami-sdm-oracle-ctc-native | 11-29 11:49 | 11-29 11:51 | 0.04 | stopped |
| remediation-gpu-rest.log | diarizen batch 32 | 11-29 11:51 | running | 1.76 | – |
<!-- generated:end -->

## BASELINE READY approvals and their evidence

### pyannote Community-1: READY since 2026-11-29 01:20 (local commit 58ce5e2a6, branch `baseline-community-ready`)
- Scope: AMI SDM 19.909 / IHM 17.049, AISHELL-4 ch0 11.691, AliMeeting ch1 20.321, VoxConverse 11.143, AVA-AVD 44.611, A = B
  (card 19.9 / 17.0 / 11.7 / 20.3 / 11.2 / 44.6).
- Official command: `python3 tools/reproduce.py community` (the release benchmark, `recipes/community_benchmark.py`), commit a1ed3bb,
  checkpoint 3533c8cf.
- Re-audit: `audit/reaudit-community/VERDICT.json`, `FINDINGS.md`. The binding is in `audit/REAUDIT.json`.
- New inference: `evidence/inputs/fresh-sample-check-20261129-0007.json`, 6/6 corpus paths byte-identical.
- Acceptance: `audit/reaudit-community/acceptance_test_run2.log` (exit 0, 0 approved-scope failures).
- Not in scope: RAMC (reference unverified, author question), MSDWild (scorer mismatch), Ego4D (licence pending).

### Dixtral: READY since 2026-11-29 02:40 (local commit, see below)
- Scope: LibriSpeechMix 1 / 2 / 3 speakers, Table 3 "QA+Summ ft" row, oracle segments, cpWER 2.154 / 3.103 / 5.604, A = B
  (paper 2.2 / 3.1 / 5.6).
- Official command: `python3 tools/reproduce.py dixtral --setting`, i.e. `recipes/dixtral_asr.sh` = official `src/main.py
  +decode=qa_ft`. Commit 5f5a57f, checkpoint Dixtral_QA @ 83d1ee56, pinned torch 2.10.0+cu128.
- Launcher (1 process instead of `torchrun` x8; hardware-forced) shown equivalent on every split: a real 8-process data path
  (CPU) and an 8-rank GPU control with 2620/2620 files identical.
- Re-audit: `audit/reaudit-dixtral/VERDICT.json` (VERIFIED, minor findings only). New inference: `evidence/inputs/fresh-sample-check-20261129-0201.json`.
- Acceptance: 178/202, 0 approved-scope failures (02:36 and 02:40).

## Models not yet READY: current stage

<!-- stage:start -->
| model | stage now (03:00) | next step | blocker / user action |
|---|---|---|---|
| DiariZen s80-md + v2 (approved together) | batch 32 (config.toml, no override) in A and B: s80-md AMI SDM 13.987 / 13.987 Strict PASS; 17 runs left (about 6 GPU-h measured) | when all 20 are done: re-run the new-inference check for community, dixtral and diarizen (regression), then audit phase 2, reuse, freeze, acceptance | none (independent audit phase 1 running: protocol, checkpoints, reference provenance) |
| DiCoW v3.3 | official tree: LibriSpeechMix-1 oracle **Strict PASS**, A = B = 1.6963 (paper 1.7), one official process each, 2620/2620; the other oracle conditions follow DiariZen, then the launcher one-batch check (`recipes/remediation_gpu_followup4.sh`), then the official segment-driver conditions (`recipes/remediation_gpu_followup3.sh`) | about 34 GPU-h in total | none; READY needs all 8 approved conditions in A and B (after tonight) |
| Nemotron 3 | NOTSOFAR-1 SC card command, both stacks: MISMATCH on speaker counting (DER inside) | the AMI SDM / AliMeeting Far card runs (unified memory) | **BLOCKED (resource)**: the swap-growth guard stopped the cu13 allocator smoke test twice. Cause measured: idle desktop apps already in swap, swappiness 60 (PROTOCOL.md 02:45). **User action (root)**: `sudo sysctl -w vm.swappiness=10`, then `systemctl --user start strict-remediation-followup` (about 2 GPU-h), then `sudo sysctl -w vm.swappiness=60` |
| LS-EEND | MISMATCH with the official `metrics.py` (21.213 / 21.568 / 17.597 against 20.76 / 20.97 / 16.66) | – | first unverifiable stage: the 8 kHz conversion. That it causes the gap is an **unverified hypothesis**, not a confirmed cause: changing it alone moves the score by -0.08/-0.28, the same order as the gap, but no tested variant closes it. No official source specifies it (README:38 points to the EEND CALLHOME recipe, which simulates at 8 kHz and does not resample); the closest SoX variant still misses (21.130 / 21.287). `audit/lseend-divergence/REPORT.md`; **user action**: send the drafted author questions (`research_baseline/AUTHOR_REQUESTS.md`, LS-EEND) |
| SPATEX | independent reproduction only (4ch fixed 13.213, 2–8 matched 14.414 against 12.9 / 14.23) | – | **BLOCKED (asset)**: the authors' test sets `data/Testset/seg_2s/*` are unpublished; upstream HEAD is still the pinned 9d0cd2d5 (checked 02:50). **User action**: send the drafted request |
| PhaseCoder | released 6M encoder: checkpoint and loader verified | – | **BLOCKED (asset)**: RSL2019/LOCATA evaluation lists, speech-frame rule, azimuth convention and the 1.5M checkpoint are unpublished; upstream HEAD is still the pinned 7db2e47 (checked 02:50). The Gemma-based Audio LLM is not released. **User action**: send the drafted request |
<!-- stage:end -->

## Official code, checkpoints and commands (recomputed on disk; details in `audit/EVIDENCE_BY_MODEL.md`)

| model | code (commit, unmodified?) | checkpoint (revision, SHA-256 of weights) | official command used |
|---|---|---|---|
| Community-1 | pyannote-audio a1ed3bb (tag 4.0.0), unmodified | pyannote/speaker-diarization-community-1 @3533c8cf; segmentation 7ad24338…, embedding 6f10ff60… | `python3 tools/reproduce.py community` (release benchmark `pyannote.audio.__main__`) |
| Dixtral | Dixtral 5f5a57f, unmodified | BUT-FIT/Dixtral_QA @83d1ee56; shards ed7c357a…, 341e1387… | `python3 tools/reproduce.py dixtral --setting` (`src/main.py +decode=qa_ft`) |
| DiariZen | DiariZen 844f5555, unmodified | s80-md @6285693d 0252b5d9…; v2 @027b3e22 689a10f0… | `bash recipes/remediation_diarizen_batch32.sh` (official DiariZenPipeline + dscore) |
| DiCoW | TS-ASR-Whisper 4f100c0, untouched tree (82/82 files equal to the commit) | BUT-FIT/DiCoW_v3_3 @c34b64d9 73dee457… | `python3 tools/dicow_official_full.py RUN --installation a|b` (one `src/main.py` process per condition) |
| Nemotron | NeMo 9b3fd80, unmodified | nvidia/Nemotron-3-Diarization @52a43267 867c53f5… | `python3 tools/nemo_card_full_runs.py STACK:CHANNEL:LATENCY` (the card's `e2e_diarize_speech.py`) |
| LS-EEND | FS-EEND adcdde13 + loader patch | ami.ckpt 5b1df8f0… | README steps 3–4 (test step, then `metrics.py`) |
| SPATEX | SPATEX 9d0cd2d5, unmodified | spatex_variable.pt 99d87335… | released builder + evaluator |
| PhaseCoder | phasecoder 7db2e47 (loader and two model lines edited; diagnostics use the release code) | checkpoints/v1 (git) | – |

Local commits (branch `baseline-community-ready`, not pushed): 58ce5e2a6 (Community-1 READY), 4aef5352d (regression after shared
verifier changes), 2220b21d0 (Dixtral READY).

## GPU time

- Used since 2026-11-28 23:28: see the generated step table above (wall time per step; steps share the GPU through the leases).
- Remaining, estimated from measured runs: DiariZen batch 32 about 6 h; DiCoW oracle conditions about 17 h and segment-driver
  conditions about 17 h; Nemotron about 2 h once unblocked. About 42 GPU-h in total, all chained in the queues
  (`strict-remediation-rest`, `strict-remediation-followup3`).

## Reboot of 2026-11-29 11:41 / 11:45 (facts and inference kept apart)
- Fact: the long boot (since 11-27 11:12) ends at 11:40:50 without a clean shutdown and without any OOM, panic or watchdog message
  in the journal. Its last events: the wired interface `eno1` came up at 11:40:45 (Tailscale "link change"), and gsd-sharing
  failed to stop a unit ("Timeout was reached"; the user systemd manager had stopped answering since about 03:30).
- Fact: a short boot followed, 11:41:49–11:42:22, ending with a session logout; the current boot began at 11:45:21.
- Inference, not proven: a manual reset or power cycle rather than an out-of-memory panic (no OOM record, MemAvailable over 40 GiB all
  night).
- Effects:
  - 15 boot-enabled job units restarted excluded work (stopped at 11:48);
  - partial RAM-backed folders were re-linked to their verified disk copies (12:00), the Dixtral pinned venvs included;
  - one DiariZen output was damaged by the power loss: the folder is kept as
    `outputs/diarizen-v2-independent-b32-voxconverse.interrupted-reboot-20261129-1140`, and the condition re-runs from nothing;
  - the acceptance test after recovery: 190/202, 0 approved-scope failures (Community-1 and Dixtral intact).

## Memory and swap (Nemotron), measured 12:00
- `free -h`: 60 GiB RAM, 42 GiB available, 53 GiB buff/cache, 11 GiB shared (/dev/shm data); swap 8 GiB file, 1.9 GiB used.
- `swapon --show`: /swap.img 8G, 1.9G used. `vm.swappiness` = 60.
- `vmstat 1 10`: si = so = 0 after the first second. /proc/vmstat: pswpin 0, pswpout 497,917 since boot. Cold pages were pushed out
  early and never read back: swap use, not memory shortage.
- The failed guard (`evidence/inputs/nemotron-managed-allocator-smoke-cu13.json`, oversubscribed phase): in 8.1 s the 18 GiB
  stress working set moved 11.9/17.8 GiB over PCIe and MemAvailable fell 47 -> 34 GiB. Reclaim swapped out 1.56 GiB (pswpout
  408,129; swap-in 17 MB), above the 1 GiB swap-growth guard; the 6 GiB MemAvailable guard was never near.
- Attempt registered (PROTOCOL.md 12:10): release the 23.8 GiB of clean page cache of our own files right before the smoke test
  (user level), guard unchanged. If it trips again, the root commands are `sudo sysctl -w vm.swappiness=10` and/or
  `sync; echo 1 | sudo tee /proc/sys/vm/drop_caches` before the chain, then `sudo sysctl -w vm.swappiness=60`.
  - Risk: none to data. Lower swappiness only makes the kernel drop page cache before swapping. Do not use `swapoff`: with
    vm.panic_on_oom=1 it removes the buffer before a panic reboot.

## Boot-enabled units that run excluded or non-official work (exact list)
- ArrayDPS (10): official-speech@array-{independent,inputs,primary,remaining-independent,remaining-primary,score-independent,score-primary,score-remaining-independent,score-remaining-primary,verified-input-links}.service
- MOSS (6): official-speech@moss-{aishell-independent,aishell-primary,ali-independent,ali-primary,independent,podcast-inputs}.service
- DiCoW on the modified trees (9): official-speech@dicow-{aligned-mixtures-primary,all-independent,ami-independent,ami-primary,lsmix1-independent,meetings-primary,mixture-masks-independent,mixtures-primary,noisy-primary}.service
- Command (not run; your setting):
  `systemctl --user disable official-speech@array-{independent,inputs,primary,remaining-independent,remaining-primary,score-independent,score-primary,score-remaining-independent,score-remaining-primary,verified-input-links}.service official-speech@moss-{aishell-independent,aishell-primary,ali-independent,ali-primary,independent,podcast-inputs}.service official-speech@dicow-{aligned-mixtures-primary,all-independent,ami-independent,ami-primary,lsmix1-independent,meetings-primary,mixture-masks-independent,mixtures-primary,noisy-primary}.service`
- Also from the pre-audit pipeline, not excluded by you but superseded: diarizen-nsf-independent (batch 4), nemo-* (max_batch_dur
  3000), dixtral-primary/independent (QA). The official queues run as `strict-remediation-*` units, which are not boot-enabled.

## Minimal user actions
0. Note: from about 03:30 the user systemd manager stopped answering `systemctl --user` (it is alive and its units keep running;
   no error in its journal). Work started after that runs as detached processes (`setsid`). A logout or reboot clears it; nothing
   is required from you for the queues.
1. Nemotron: lower swappiness with root as above, then start the unit.
2. Author requests (LS-EEND, SPATEX, PhaseCoder, RAMC reference for Community-1 / DiariZen): drafts in `research_baseline/AUTHOR_REQUESTS.md`, not sent.
3. Ego4D licence keys (Community-1 Ego4D dev).
4. The capture rig's night N02 ended with 0/4 usable pairs because slot S06 has no speaker (`uma16-data-gen/data/N02_2026-11-29/night.log`); not touched.
