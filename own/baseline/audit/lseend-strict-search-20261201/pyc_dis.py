"""Disassemble a .pyc blob from the official repository (git show REV:PATH) into text,
without executing it. Usage: python3.9 -I pyc_dis.py REPO REV PATH"""
import dis, io, marshal, subprocess, sys, types
repo, rev, path = sys.argv[1:4]
blob = subprocess.run(["git", "-C", repo, "show", f"{rev}:{path}"], capture_output=True, check=True).stdout
co = marshal.loads(blob[16:])
buf = io.StringIO()
def show(c, depth=0):
    print(f"### code {c.co_name} firstline={c.co_firstlineno} file={c.co_filename}", file=buf)
    print("consts:", [k for k in c.co_consts if not isinstance(k, types.CodeType)], file=buf)
    print("names:", c.co_names, file=buf)
    print("varnames:", c.co_varnames, file=buf)
    dis.dis(c, file=buf, depth=0)
    for k in c.co_consts:
        if isinstance(k, types.CodeType):
            show(k, depth + 1)
show(co)
sys.stdout.write(buf.getvalue())
