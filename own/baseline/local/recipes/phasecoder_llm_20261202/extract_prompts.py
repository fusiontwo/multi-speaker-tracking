"""Extract Appendix D system prompts and user-prompt variations verbatim from the arXiv v2 LaTeX source."""
import hashlib, json, re, sys, textwrap
src = sys.argv[1]; out = sys.argv[2]
tex = open(src, encoding='utf-8').read()
lines = tex.split('\n')
def section(start_pat, end_pat):
    s = next(i for i, l in enumerate(lines) if re.search(start_pat, l))
    e = next(i for i in range(s + 1, len(lines)) if re.search(end_pat, lines[i]))
    return lines[s:e]
def listing(block):
    s = next(i for i, l in enumerate(block) if l.strip().startswith('\\begin{lstlisting}'))
    e = next(i for i in range(s + 1, len(block)) if block[i].strip().startswith('\\end{lstlisting}'))
    body = block[s + 1:e]
    rest = textwrap.dedent('\n'.join(body[1:])).split('\n')   # T3's first line is unindented, the rest by 2 spaces
    return '\n'.join([body[0].strip()] + rest).strip('\n')
def items(block):
    groups, cur, name = {}, None, 'all'
    for l in block:
        m = re.match(r'\\noindent \\textbf\{(.*)\}', l.strip())
        if m:
            name = m.group(1).replace('(', '').replace(')', '').strip(); continue
        m = re.match(r'\\item (.*)', l.strip())
        if m:
            t = m.group(1).replace('\\{', '{').replace('\\}', '}').replace("\\'", "'")
            groups.setdefault(name, []).append(t.strip())
    return groups
T = {}
heads = [('T1', r'subsection\{Task 1: Two-source', r'subsection\{Task 2:'),
         ('T2', r'subsection\{Task 2: Reasoning', r'subsection\{Task 3:'),
         ('T3', r'subsection\{Task 3: Multi-source', r'subsection\{Task 4:'),
         ('T4', r'subsection\{Task 4: Targeted', r'section\{Ablation of Encoder\}')]
for k, a, b in heads:
    blk = section(a, b)
    T[k] = dict(system=listing(blk), user=items(blk[next(i for i, l in enumerate(blk) if 'User Prompt Variations' in l):]))
json.dump(dict(source=src, source_sha256=hashlib.sha256(tex.encode()).hexdigest(), tasks=T), open(out, 'w'), indent=1, ensure_ascii=False)
for k, v in T.items():
    print(k, len(v['system']), {g: len(x) for g, x in v['user'].items()})
