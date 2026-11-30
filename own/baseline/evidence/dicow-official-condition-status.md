# DiCoW approved conditions, from their own records (2026-11-30 09:11:42, `python3 tools/dicow_condition_status.py`)

Generated from the official whole-condition records and the launcher records, not from the combined tables (which cannot
show an AMI PASS until the verdict-code fix of evidence/verdict-code-fix-20261129 is applied). Launcher column: even count,
identical last batch, or the 8-process tcpWER (a / b). SHA-256 of every record in the .json file.

| dataset | condition | paper | A | B | launcher a / b | state |
|---|---|---:|---:|---:|---|---|
| LibriSpeechMix 1 speaker | oracle | 1.7 | 1.6963 | 1.6963 | even / even | verified individually |
| LibriSpeechMix 1 speaker | DiariZen | 1.8 | 1.7735 | 1.7735 | identical / identical | verified individually |
| LibriSpeechMix 2 speakers | oracle | 2.1 | 2.1444 | 2.1444 | even / even | verified individually |
| LibriSpeechMix 2 speakers | DiariZen | 3.1 | 3.0885 | 3.0885 | identical / identical | verified individually |
| AMI SDM | oracle | 14.5 | 14.4300 | 14.4300 | 14.4345 / 14.4345 | verified individually |
| AMI SDM | DiariZen | 18.6 | 18.5814 | 18.5814 | 18.5825 / 18.5825 | verified individually |
| AMI IHM-mix | oracle | 11.0 | 10.9830 | 10.9830 | 10.9830 / 10.9830 | verified individually |
| AMI IHM-mix | DiariZen | 15.2 | 15.2556 | 15.2556 | even / even | verified individually |

Verified individually: 8 of 8.
