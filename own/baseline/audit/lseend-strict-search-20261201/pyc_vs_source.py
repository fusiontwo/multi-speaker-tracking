"""Compare a tracked cpython-39 .pyc with the compiled tracked source of the same module
(compile() only, nothing executed). Prints a unified diff of normalised disassembly.
Usage: python3.9 -I pyc_vs_source.py REPO REV PYC_PATH SRC_PATH"""
import difflib, dis, io, marshal, re, subprocess, sys, types
repo, rev, pyc, src = sys.argv[1:5]
blob = subprocess.run(["git", "-C", repo, "show", f"{rev}:{pyc}"], capture_output=True, check=True).stdout
code_pyc = marshal.loads(blob[16:])
text = subprocess.run(["git", "-C", repo, "show", f"{rev}:{src}"], capture_output=True, check=True).stdout
code_src = compile(text, code_pyc.co_filename, "exec", dont_inherit=True)
def render(co):
    buf = io.StringIO()
    def show(c):
        print(f"### {c.co_name}", file=buf)
        print("consts:", [k for k in c.co_consts if not isinstance(k, types.CodeType)], file=buf)
        print("names:", c.co_names, file=buf)
        for ins in dis.get_instructions(c):
            arg = ins.argrepr
            arg = re.sub(r" at 0x[0-9a-f]+", "", arg); arg = re.sub(r"line \d+", "", arg)
            print(ins.opname, arg, file=buf)
        for k in c.co_consts:
            if isinstance(k, types.CodeType):
                show(k)
    show(co)
    return buf.getvalue().splitlines()
d = list(difflib.unified_diff(render(code_pyc), render(code_src), "pyc", "source", lineterm="", n=2))
print("\n".join(d) if d else "IDENTICAL (bytecode, consts, names; line numbers ignored)")
