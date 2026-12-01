"""Read the headers and code-object metadata of the cpython-39 .pyc files tracked in the
official FS-EEND repository (read via `git show`, nothing written to the repository).
Run with the Python 3.9 interpreter, isolated (-I). marshal.loads only builds code objects;
nothing is executed."""
import datetime, hashlib, json, marshal, struct, subprocess, sys, types

repo, rev = sys.argv[1], sys.argv[2]
names = subprocess.run(["git", "-C", repo, "ls-tree", "-r", "--name-only", rev],
                       capture_output=True, text=True, check=True).stdout.split()
out = []
for n in names:
    if not n.endswith(".pyc"):
        continue
    blob = subprocess.run(["git", "-C", repo, "show", f"{rev}:{n}"], capture_output=True, check=True).stdout
    magic = blob[:4]
    flags = struct.unpack("<I", blob[4:8])[0]
    rec = {"path": n, "sha256": hashlib.sha256(blob).hexdigest(), "bytes": len(blob),
           "magic": magic.hex(), "flags": flags}
    if flags == 0:
        mtime, size = struct.unpack("<II", blob[8:16])
        rec["source_mtime_utc"] = datetime.datetime.fromtimestamp(mtime, datetime.timezone.utc).isoformat()
        rec["source_mtime_+0800"] = datetime.datetime.fromtimestamp(mtime, datetime.timezone(datetime.timedelta(hours=8))).isoformat()
        rec["source_size"] = size
    try:
        co = marshal.loads(blob[16:])
        rec["co_filename"] = co.co_filename
        names_set = set()
        def walk(c, prefix=""):
            for k in c.co_consts:
                if isinstance(k, types.CodeType):
                    q = f"{prefix}{k.co_name}"
                    names_set.add((q, k.co_firstlineno))
                    walk(k, q + ".")
        walk(co)
        rec["functions"] = sorted(f"{a}@{b}" for a, b in names_set)
        strs = set()
        def strings(c):
            for k in c.co_consts:
                if isinstance(k, str) and ("/" in k or "8k" in k or "8000" in k or "sox" in k.lower() or "resampl" in k.lower()):
                    strs.add(k)
                elif isinstance(k, types.CodeType):
                    strings(k)
        strings(co)
        rec["path_like_constants"] = sorted(strs)
    except Exception as e:  # noqa
        rec["error"] = repr(e)
    out.append(rec)
json.dump(out, sys.stdout, indent=1)
