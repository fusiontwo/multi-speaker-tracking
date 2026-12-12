"""Exit 0 if a DiCoW official step need not run again: its record passed, was written by the current version of its tool, and
its cut set is unchanged (a driver's own cut set; for a DiariZen-segment decode or launcher check, the cut set of the
installation's current driver record). Read-only. Used by tools/reproduce.py (the same test as recipes/dicow_official_queue_20261129*.sh).

    python3 tools/dicow_step_done.py RECORD TOOL [DRIVER_RECORD]
"""
import hashlib
import json
from pathlib import Path
import sys

h = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
load = lambda p: json.loads(Path(p).read_bytes()) if Path(p).is_file() else {}
record, tool, driver = (sys.argv[1:] + [None])[:3]
d, m = load(record), load(record).get('diar_manifest')
ok = (d.get('passed') is True and d.get('tool_sha256') == h(tool) and (not m or (Path(m).is_file() and h(m) == d.get('diar_manifest_sha256')))
      and (driver is None or (load(driver).get('passed') is True and d.get('diarization_manifest_sha256', d.get('diar_manifest_sha256'))
                              == load(driver).get('diar_manifest_sha256'))))
sys.exit(0 if ok else 1)
