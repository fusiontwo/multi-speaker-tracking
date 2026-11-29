# System maintenance evidence, 2026-11-29 (copied here from the session scratch area so it is not kept only in a temporary folder)

- Boot autostart, user approval "Execution Continuation & System Maintenance Approval" §4, 17:56:
  - `symlinks-before.txt`, `symlinks-after1.txt` (after the one-unit trial), `symlinks-after.txt`, `symlinks-removed.diff`: every
    symlink under ~/.config/systemd/user before and after `systemctl --user disable` (no `--now`) of the 25 excluded units.
  - 50 symlinks were removed, the .wants link and the instance link of each of the 25 units. Nothing was added. The template
    link and the other 24 enabled units are unchanged.
- tmpfs leftovers, user approval §3:
  - `verify_disk_copies.py` -> `disk-copies-vs-relocation-record.json` (17:58): the inventories of the five disk copies against
    `staging/shm-relocated/RELOCATED.json`. Three are identical. The two Dixtral environments differ only in `runtime.json`,
    whose python path the 13:26 runtime check rewrote; `verify_dixtral_runtime.py` shows every other entry identical.
  - `resident.py` (read-only mincore), 18:5x: 4.67 of the 4.71 GiB rsl2019 partial copy were in swap.
  - Deleted at the 19:36 boundary: `../inputs/tmpfs-leftover-cleanup-20261129.json`.
- Nemotron memory gate dry runs at 19:31 (`nemotron-memory-gate-*.json`): the first one flagged a network-driver boot line
  ("XID 688"), and the pattern was narrowed to NVIDIA's "NVRM: Xid" before registration. These are not attempts; no test ran.
- `tables-partial-20151538/`: the three tables that the failed table step of 20:14:49-20:15:38 had partly rewritten. The repository
  versions were restored to the last consistent commit (PROTOCOL.md, outcome of 20:18).
