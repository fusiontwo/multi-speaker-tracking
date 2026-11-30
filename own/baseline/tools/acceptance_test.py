"""Final acceptance test of the BASELINE READY package (research_baseline/BASELINES_FROZEN.json).

    python3 tools/acceptance_test.py

1. every SHA-256 in BASELINES_FROZEN.json against the file on disk (runner, scripts, lock files, verification evidence);
   every source tree at its pinned commit, each edited file equal to the commit's file plus documented patches (patches/);
   every DiCoW Strict PASS condition with its own direct official-implementation check, byte-identical;
2. every file of the frozen checkpoints against locks/hub.json (SHA-256 where recorded, git blob otherwise) and locks/direct.json;
3. every environment of the package against its lock file (installed distributions, name==version);
4. stored results: `tools/results.py --model M` re-verifies completeness and hashes of every scored folder and recomputes the
   DiCoW, Dixtral and LS-EEND scores; here, in addition, DiariZen's dscore output and pyannote's benchmark DER are recomputed
   from the stored RTTMs with the official scorers;
5. the master-table rows of every frozen condition against the frozen values.
6. integrity (independent audit remediation 2026-11-28): the content of every verification evidence file (failed, missing or
   stale evidence fails), whole-condition coverage, both sides of an equivalence check executed, reference and metric of every
   re-score equal to the scored ones, a re-score bound never wider than the tolerance, and agreement between the cards, the
   master table, the frozen manifest and research_baseline/approved_scope.json.
Every check is tagged 'approved' (a BASELINE READY condition or the package) or 'outside' (a condition of a READY model that is not
Strict PASS); outside failures are reported, never hidden. No GPU is used and no lease is taken. Writes
evidence/inputs/acceptance-test-<time>.json; exits 1 if any approved-scope check fails.

    python3 tools/acceptance_test.py --negative-tests   # plant one fault per rule; every fault must be reported as a failure
"""
import csv
import hashlib
import json
import os
import re
from pathlib import Path
import shlex
import subprocess
import sys
import time

base = Path(__file__).resolve().parents[1]
r = (base/'.artifacts').resolve()


# ---- integrity rules (pure functions: inputs in, (ok, problems) out), shared by the main flow and the negative tests ----
# Every rule is fail-closed: a missing, malformed, non-finite, partial, duplicated, stale or self-attested input is a failure.
def rule_listed_files(listing, root):
    """Every file a manifest lists exists, has its recorded SHA-256 and records success. A log with a traceback or a failed command
    fails. A reuse log (reproduce-baselines-reuse-*.log) must start with the '# tools {...}' header that tools/reproduce.py writes
    (SHA-256 of the tools it ran), every one equal to the current file, and end with 'EXIT 0'. A JSON record with a non-zero
    returncode or passed=false anywhere in it fails."""
    problems = [] if listing else ['nothing listed']
    def failed_json(value):
        if isinstance(value, dict):
            return value.get('passed') is False or value.get('returncode') not in (None, 0) or any(failed_json(v) for v in value.values())
        return isinstance(value, list) and any(failed_json(v) for v in value)
    for f, h in listing.items():
        path = Path(root)/f
        if not path.is_file():
            problems.append(f'missing: {f}')
            continue
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != h:
            problems.append(f'changed: {f}')
            continue
        text = data.decode(errors='replace')
        if path.suffix == '.log':
            if re.search(r'^(Traceback|failed \(|FAILED)', text, re.M):
                problems.append(f'records a failure: {f}')
            if path.name.startswith('reproduce-baselines-reuse-'):
                header = re.match(r'# tools (\{.*\})\n', text)
                tools = json.loads(header.group(1)) if header else {}
                stale = sorted(t for t, s in tools.items() if not (Path(root)/t).is_file()
                               or hashlib.sha256((Path(root)/t).read_bytes()).hexdigest() != s)
                if not tools or stale:
                    problems.append(f'reuse log not bound to the current tools: {f} ' + (f'(changed since: {stale[:3]})' if stale else '(no tools header)'))
                if text.rstrip().splitlines()[-1:] != ['EXIT 0']:
                    problems.append(f'reuse log does not end with EXIT 0: {f}')
        elif path.suffix == '.json':
            try:
                if failed_json(json.loads(text)):
                    problems.append(f'records a failed run: {f}')
            except ValueError:
                problems.append(f'not valid JSON: {f}')
    return not problems, problems


def rule_fresh_sample(evidence, tool_sha, models):
    """Fresh-sample evidence: written by the current tool version; for every model present, every exit code anywhere in its entry
    0, an identity verdict True, and the stored outputs it was compared with recorded (stored_sha256[model]: path -> SHA-256)
    and still unchanged on disk, so evidence about outputs that were replaced since is stale."""
    problems = []
    if evidence.get('tool_sha256') != tool_sha:
        problems.append('stale: written by another version of tools/fresh_sample_check.py (or no tool hash recorded)')
    verdict = evidence.get('identical')
    if not isinstance(verdict, dict):
        problems.append('no identity verdict recorded')
        verdict = {}
    stored = evidence.get('stored_sha256') if isinstance(evidence.get('stored_sha256'), dict) else {}
    def codes(value):
        if isinstance(value, dict):
            return ([value['returncode']] if 'returncode' in value else []) + [c for v in value.values() for c in codes(v)]
        return [c for v in value for c in codes(v)] if isinstance(value, list) else []
    for model in models:
        entry = evidence.get('models', {}).get(model)
        found = codes(entry) if entry is not None else []
        if entry is None:
            problems.append(f'{model}: missing')
        elif not found or any(code != 0 for code in found):
            problems.append(f'{model}: a sub-check failed or recorded no exit code (exit codes {found})')
        elif verdict.get(model) is not True:
            problems.append(f'{model}: fresh outputs not identical to the stored ones')
        files = stored.get(model)
        if not isinstance(files, dict) or not files:
            problems.append(f'{model}: the stored outputs compared are not recorded (stored_sha256)')
        else:
            changed = [p for p, h in files.items() if not Path(p).is_file() or hashlib.sha256(Path(p).read_bytes()).hexdigest() != h]
            if changed:
                problems.append(f'{model}: stale: {len(changed)} stored output(s) missing or replaced since the check, e.g. {changed[0]}')
    return not problems, problems


def rule_coverage(scored, expected):
    """A score or an equivalence covers the whole condition: the decoded recording ids equal the official roster, both non-empty
    and without duplicates. Counts alone cannot show coverage (2620 entries may hide duplicates), so both arguments must be
    collections of recording ids."""
    ok_type = lambda x: isinstance(x, (list, tuple, set, frozenset)) and all(isinstance(i, str) for i in x)
    if not (ok_type(scored) and ok_type(expected)):
        return False, [f'coverage needs recording ids, got {type(scored).__name__} and {type(expected).__name__}']
    scored, expected = list(scored), list(expected)
    problems = []
    if not expected:
        problems.append('empty official roster')
    duplicates = len(scored) - len(set(scored))
    if duplicates or len(expected) != len(set(expected)):
        problems.append(f'{duplicates} duplicated decoded ids' if duplicates else 'duplicated ids in the official roster')
    missing, extra = set(expected) - set(scored), set(scored) - set(expected)
    if missing or extra:
        problems.append(f'{len(missing)} recordings never decoded, {len(extra)} not in the roster')
    return not problems, problems


def rule_both_sides(record):
    """An equivalence record proves that both implementations ran in this check: distinct output folders, no shared output
    inode, a recorded start time with every official output written after it, the official process's exit code 0, and an
    official log that holds output of the process itself (more than the COMMAND preamble a wrapper writes before starting it)
    and names the official interpreter, or else an interpreter record written by the official process during the check
    (official['interpreter_evidence']: a JSON file with python = sys.executable, written after the start)."""
    problems = []
    official, modified = record.get('official', {}), record.get('modified', {})
    a, b = Path(official.get('outputs', '')), Path(modified.get('outputs', ''))
    if not official.get('outputs') or not modified.get('outputs') or a.resolve() == b.resolve():
        problems.append('the two sides do not have distinct output folders')
    else:
        files_a = [p for p in a.rglob('*') if p.is_file()]
        inodes_b = {p.stat().st_ino for p in b.rglob('*') if p.is_file()}
        if not files_a:
            problems.append('the official side wrote no output')
        if any(p.stat().st_ino in inodes_b for p in files_a):
            problems.append('an output file is shared between the two sides')
        started = record.get('started_unix')
        if not isinstance(started, (int, float)) or isinstance(started, bool):
            problems.append('no start time recorded: the outputs cannot be tied to this check')
        elif files_a and min(p.stat().st_mtime for p in files_a) < started:
            problems.append('official outputs older than the check: not produced by it')
    if official.get('returncode') != 0:
        problems.append(f"official process exit code not recorded as 0 ({official.get('returncode')!r})")
    log = Path(official.get('log', ''))
    text = log.read_text(errors='replace') if official.get('log') and log.is_file() else ''
    named = bool(text) and official.get('python', '\0') in text
    proof = Path(official.get('interpreter_evidence') or '\0')
    if text and not named and proof.is_file() and isinstance(record.get('started_unix'), (int, float)):
        try:
            named = json.loads(proof.read_text()).get('python') == official.get('python') and proof.stat().st_mtime >= record['started_unix']
        except ValueError:
            named = False
    if not named:
        problems.append('no official log (or interpreter record of the run) naming the official interpreter')
    elif not [l for l in text.splitlines() if l.strip() and not l.startswith('COMMAND ')]:
        problems.append('the official log holds only the wrapper preamble: the official process wrote nothing')
    return not problems, problems


def rule_reference(recorded, used_path, recorded_metric, used_metric):
    """A re-score uses the scored metric and the official reference. RECORDED is the reference's provenance record (from the
    protocol registry, never from the run under test): dict(sha256=..., source=<official URL or commit:path>, post_hoc=bool,
    post_hoc_decision=<id in research_baseline/post_hoc_decisions.json, adopted>). A bare hash, which a runner records about
    the file it happened to read, proves only which file was used, so it fails."""
    problems = []
    if not isinstance(recorded, dict) or not recorded.get('sha256') or not recorded.get('source'):
        problems.append('no provenance record for the reference (a hash the runner recorded is self-attested)')
        recorded = recorded if isinstance(recorded, dict) else {}
    if recorded.get('post_hoc') is not False and not recorded.get('post_hoc_decision'):
        problems.append('reference not shown to be fixed before the scores, and no adopted post-hoc decision named')
    if not Path(used_path).is_file() or hashlib.sha256(Path(used_path).read_bytes()).hexdigest() != recorded.get('sha256'):
        problems.append(f'reference {used_path} is not the registered reference')
    if recorded_metric != used_metric:
        problems.append(f'metric {used_metric} is not the scored metric {recorded_metric}')
    return not problems, problems


def rule_rescore(stored, rescored, published, bound, tolerance):
    """A re-score agrees with the stored value within the rounding bound, and the verdict holds for the re-scored value too, so a
    bound wider than the tolerance can never carry a PASS (audit/diarization minor: the AVA-AVD bound reached 0.136). Every input
    must be a finite number and the bound non-negative."""
    import math
    values = dict(stored=stored, rescored=rescored, published=published, bound=bound, tolerance=tolerance)
    bad = [k for k, x in values.items() if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x)]
    if bad:
        return False, [f'not a finite number: {bad}']
    problems = []
    if bound < 0:
        problems.append(f'negative rounding bound {bound}')
    if abs(rescored-stored) > bound:
        problems.append(f'|{rescored} - {stored}| > bound {bound}')
    if abs(rescored-published) > tolerance or abs(stored-published) > tolerance:
        problems.append(f'outside {published} +- {tolerance} after re-scoring')
    return not problems, problems


def rule_consistency(cards_text, ready, frozen_models, frozen_pass, master_status, scope_ids):
    """The cards, the computed readiness, the frozen manifest, the master table and the approved scope agree.
    Cards: every line with the word READY (any case, any punctuation or markup around it) is a claim about the models named on
    that line, or else under the nearest heading that names one. It is a denial when a negation (no, not, never, before, until,
    awaiting, pending, needed, required, without, unless) precedes READY on the line. A claim nobody can be attributed to fails;
    'no model ... READY' is allowed only when nothing is READY; a READY model needs a claim and no denial; every other model
    needs no claim. Every 'N Strict PASS' on a line attributed to a model must equal that model's PASS count in the master
    table (condition ids are '<model>-<hash>'). A READY model must have every approved-scope condition PASS and frozen."""
    problems = []
    names = dict(community=('community', 'pyannote'), diarizen=('diarizen',), dicow=('dicow',), dixtral=('dixtral',),
                 lseend=('ls-eend', 'lseend'), nemotron=('nemotron',), spatex=('spatex',), phasecoder=('phasecoder',),
                 moss=('moss',), arraydps=('arraydps',))
    keys = set(names) | set(ready) | set(frozen_models) | set(frozen_pass) | set(scope_ids) | {c.rsplit('-', 1)[0] for c in master_status}
    def named(text):
        low = text.lower()
        return {k for k in keys if any(re.search(rf'(?<![a-z0-9]){re.escape(a)}(?![a-z0-9])', low) for a in names.get(k, ()) + (k,))}
    claims, denials, heading = {}, set(), set()
    for number, line in enumerate(cards_text.splitlines(), 1):
        if re.match(r'\s*#', line):
            heading = named(line) or heading
        models = named(line) or heading
        for match in re.finditer(r'(?<![a-z0-9])ready(?![a-z0-9])', line, re.I):
            before = line[:match.start()].lower()
            negated = re.search(r"(?<![a-z])(no|not|never|before|until|awaiting|pending|needed|required|without|unless)(?![a-z])|n't", before)
            if negated and re.search(r'(?<![a-z])no(?![a-z])\W+(?:\w+\W+){0,2}?models?(?![a-z])', before):
                if ready:
                    problems.append(f'line {number}: says no model is READY, but {sorted(ready)} are')
            elif not models:
                problems.append(f'line {number}: a READY statement not attributable to any model: {line.strip()[:80]!r}')
            elif negated:
                denials |= models
            else:
                for m in models:
                    claims.setdefault(m, number)
        for match in re.finditer(r'(\d+)\s+strict\s+pass', line, re.I):
            for m in models:
                actual = sum(1 for c, s in master_status.items() if c.rsplit('-', 1)[0] == m and s == 'PASS')
                if int(match.group(1)) != actual:
                    problems.append(f'line {number}: says {match.group(1)} Strict PASS for {m}, the master table has {actual}')
    if not ready and not re.search(r'no model is baseline ready', cards_text, re.I):
        problems.append('the cards do not say that no model is BASELINE READY')
    for model, line in sorted(claims.items()):
        if model not in ready:
            problems.append(f'line {line}: cards claim BASELINE READY for {model}, which is not computed READY')
    for model in ready:
        if model not in claims or model in denials:
            problems.append(f'the card of READY model {model} does not say so, or also denies it')
    if set(frozen_models) != set(ready):
        problems.append(f'frozen models {sorted(frozen_models)} differ from the READY models {sorted(ready)}')
    for model, ids in frozen_pass.items():
        bad = [c for c in ids if master_status.get(c) != 'PASS']
        if bad:
            problems.append(f'{model}: frozen Strict PASS not PASS in the master table: {bad[:3]}')
    for model in ready:
        ids = scope_ids.get(model, [])
        bad = [c for c in ids if master_status.get(c) != 'PASS']
        unfrozen = [c for c in ids if c not in set(frozen_pass.get(model, []))]
        if bad or not ids or unfrozen:
            problems.append(f'{model}: approved scope empty, has non-PASS conditions {bad[:3]} or conditions not frozen {unfrozen[:3]}')
    return not problems, problems
def condition_status(model, keyword, variant=None):
    """Status of the frozen condition(s) of MODEL whose dataset starts with KEYWORD (and whose condition contains VARIANT).
    Fail-closed: 'PASS' when ANY matching frozen condition is PASS, so a re-score that cannot be tied to one condition still
    blocks the exit code when it could concern a PASS (two matches used to return None, which meant 'outside')."""
    found = [c['status'] for c in frozen['baselines'].get(model, {}).get('conditions', {}).values()
             if c['dataset'].startswith(keyword) and (variant is None or variant in c['condition'])]
    return 'PASS' if 'PASS' in found else ('+'.join(sorted(set(found))) or None)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def negative_tests():
    """Plant one fault per rule (and keep one correct input per rule); a fault that is not reported is a failure of this test.
    Includes every bypass of the independent re-audit harness (audit/reaudit-verifiers/harness.py, 2026-11-28 23:18)."""
    import os, tempfile
    global frozen
    cases = []
    def expect(name, outcome, want):
        cases.append(dict(case=name, expected_ok=want, got_ok=bool(outcome[0]), problems=outcome[1], caught=bool(outcome[0]) == want))
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        (t/'e.json').write_text('{}')
        good = {'e.json': hashlib.sha256(b'{}').hexdigest()}
        expect('listed files: correct', rule_listed_files(good, t), True)
        expect('listed files: an evidence file is missing', rule_listed_files(dict(good, **{'gone.json': 'x'}), t), False)
        expect('listed files: an evidence file changed', rule_listed_files({'e.json': '0'*64}, t), False)
        expect('listed files: nothing listed', rule_listed_files({}, t), False)
        (t/'tools').mkdir()
        (t/'tools/results.py').write_text('x')
        tools = json.dumps({'tools/results.py': hashlib.sha256(b'x').hexdigest()})
        def listing(name, text):
            (t/name).write_text(text)
            return {name: hashlib.sha256(text.encode()).hexdigest()}
        expect('listed files: reuse log bound to the current tools, EXIT 0',
               rule_listed_files(listing('reproduce-baselines-reuse-1.log', f'# tools {tools}\n# community\nok\nEXIT 0\n'), t), True)
        expect('listed files: reuse log without the tools header (pre-repair log)',
               rule_listed_files(listing('reproduce-baselines-reuse-2.log', '# community\nready models 5\nEXIT 0\n'), t), False)
        expect('listed files: reuse log written by another version of a tool',
               rule_listed_files(listing('reproduce-baselines-reuse-3.log', '# tools {"tools/results.py": "' + '0'*64 + '"}\nEXIT 0\n'), t), False)
        expect('listed files: reuse log that records a failed run',
               rule_listed_files(listing('reproduce-baselines-reuse-4.log', f'# tools {tools}\nTraceback (most recent call last):\nfailed (1): x\nEXIT 1\n'), t), False)
        expect('listed files: reuse log that does not end with EXIT 0',
               rule_listed_files(listing('reproduce-baselines-reuse-5.log', f'# tools {tools}\n# community\n'), t), False)
        expect('listed files: JSON record with a nested failed sub-check',
               rule_listed_files(listing('r.json', json.dumps(dict(models=dict(a=dict(returncode=0, inner=dict(returncode=1)))))), t), False)
        tool = 'a'*64
        (t/'stored.rttm').write_text('stored')
        stored = {'x': {str(t/'stored.rttm'): hashlib.sha256(b'stored').hexdigest()}, 'y': {str(t/'stored.rttm'): hashlib.sha256(b'stored').hexdigest()}}
        ok_evidence = dict(tool_sha256=tool, identical=dict(x=True, y=True), stored_sha256=stored,
                           models=dict(x=dict(returncode=0), y=dict(m1=dict(returncode=0), m2=dict(returncode=0))))
        expect('fresh sample: correct', rule_fresh_sample(ok_evidence, tool, ['x', 'y']), True)
        bad = json.loads(json.dumps(ok_evidence)); bad['models']['x']['returncode'] = 1
        expect('fresh sample: a sub-check exited 1', rule_fresh_sample(bad, tool, ['x', 'y']), False)
        bad = json.loads(json.dumps(ok_evidence)); bad['models']['y']['m2']['returncode'] = 1
        expect('fresh sample: a nested sub-check exited 1', rule_fresh_sample(bad, tool, ['x', 'y']), False)
        bad = json.loads(json.dumps(ok_evidence)); bad['models']['x'] = dict(returncode=0, readme_check=dict(returncode=1))
        expect('fresh sample: top-level exit 0 hides a nested sub-check that exited 1', rule_fresh_sample(bad, tool, ['x', 'y']), False)
        bad = json.loads(json.dumps(ok_evidence)); bad['identical']['x'] = False
        expect('fresh sample: outputs not identical', rule_fresh_sample(bad, tool, ['x', 'y']), False)
        expect('fresh sample: stale tool version', rule_fresh_sample(ok_evidence, 'b'*64, ['x', 'y']), False)
        expect('fresh sample: a model missing', rule_fresh_sample(ok_evidence, tool, ['x', 'y', 'z']), False)
        bad = json.loads(json.dumps(ok_evidence)); del bad['identical']
        expect('fresh sample: no verdict recorded (older tool)', rule_fresh_sample(bad, tool, ['x', 'y']), False)
        bad = json.loads(json.dumps(ok_evidence)); del bad['stored_sha256']
        expect('fresh sample: stored outputs compared not recorded (old evidence)', rule_fresh_sample(bad, tool, ['x', 'y']), False)
        bad = json.loads(json.dumps(ok_evidence)); bad['stored_sha256']['y'] = {str(t/'stored.rttm'): '0'*64}
        expect('fresh sample: stored outputs replaced since the check (same tool hash)', rule_fresh_sample(bad, tool, ['x', 'y']), False)
        ids = [f'r{i:04d}' for i in range(2620)]
        expect('coverage: whole condition', rule_coverage(ids, ids), True)
        expect('coverage: empty output', rule_coverage([], []), False)
        expect('coverage: partial sample', rule_coverage(ids[:32], ids), False)
        expect('coverage: count unknown', rule_coverage(None, ids), False)
        expect('coverage: 2620 entries with 100 duplicates', rule_coverage(ids[:2520] + ids[:100], ids), False)
        expect('coverage: bare counts', rule_coverage(2620, 2620), False)
        expect('coverage: a boolean for a 1-recording condition', rule_coverage(True, 1), False)
        start = time.time() - 5
        off, mod = t/'official', t/'modified'
        off.mkdir(); mod.mkdir()
        (off/'h.txt').write_text('a'); (mod/'h.txt').write_text('a')
        (t/'official.log').write_text('COMMAND ["/env/dicow-official-torch270/bin/python"]\nrunning /env/dicow-official-torch270/bin/python decode\n')
        record = dict(started_unix=start, official=dict(outputs=str(off), log=str(t/'official.log'), python='/env/dicow-official-torch270/bin/python',
                                                        returncode=0), modified=dict(outputs=str(mod)))
        expect('both sides: both ran', rule_both_sides(record), True)
        expect('both sides: one folder read twice', rule_both_sides(dict(record, modified=dict(outputs=str(off)))), False)
        expect('both sides: official log missing', rule_both_sides(dict(record, official=dict(record['official'], log=str(t/'none.log')))), False)
        (t/'plain.log').write_text('decoding 32 recordings\n'); (off/'runtime.json').write_text(json.dumps(dict(python='/env/dicow-official-torch270/bin/python')))
        expect('both sides: interpreter named by the run\'s own record', rule_both_sides(dict(record, official=dict(record['official'], log=str(t/'plain.log'),
                                                                                       interpreter_evidence=str(off/'runtime.json')))), True)
        expect('both sides: interpreter record of another interpreter', rule_both_sides(dict(record, official=dict(record['official'], log=str(t/'plain.log'),
                                                                                       python='/env/dicow-paper/bin/python', interpreter_evidence=str(off/'runtime.json')))), False)
        expect('both sides: log names another interpreter', rule_both_sides(dict(record, official=dict(record['official'], python='/env/dicow-paper/bin/python'))), False)
        expect('both sides: official outputs older than the check', rule_both_sides(dict(record, started_unix=time.time() + 60)), False)
        expect('both sides: no start time recorded', rule_both_sides({k: v for k, v in record.items() if k != 'started_unix'}), False)
        expect('both sides: official exit code not recorded', rule_both_sides(dict(record, official={k: v for k, v in record['official'].items() if k != 'returncode'})), False)
        (t/'preamble.log').write_text('COMMAND ["/env/dicow-official-torch270/bin/python", "src/main.py"]\n')
        expect('both sides: the official log is only the wrapper preamble', rule_both_sides(dict(record, official=dict(record['official'], log=str(t/'preamble.log')))), False)
        (t/'empty').mkdir()
        expect('both sides: official side wrote nothing', rule_both_sides(dict(record, official=dict(record['official'], outputs=str(t/'empty')))), False)
        (mod/'h.txt').unlink(); os.link(off/'h.txt', mod/'h.txt')
        expect('both sides: an output shared by hard link', rule_both_sides(record), False)
        (t/'ref.rttm').write_text('SPEAKER x 1 0.0 1.0 <NA> <NA> a <NA> <NA>\n'); (t/'other.rttm').write_text('SPEAKER x 1 0.0 2.0 <NA> <NA> a <NA> <NA>\n')
        ref_sha = hashlib.sha256((t/'ref.rttm').read_bytes()).hexdigest()
        official_ref = dict(sha256=ref_sha, source='https://example.org/repo@0123456789ab:test/ref.rttm', post_hoc=False)
        expect('reference: same official reference and metric', rule_reference(official_ref, t/'ref.rttm', 'DER_percent', 'DER_percent'), True)
        expect('reference: another reference', rule_reference(official_ref, t/'other.rttm', 'DER_percent', 'DER_percent'), False)
        expect('reference: another metric', rule_reference(official_ref, t/'ref.rttm', 'DER_percent', 'JER_percent'), False)
        expect('reference: a bare hash the runner recorded (self-attested)', rule_reference(ref_sha, t/'ref.rttm', 'DER_percent', 'DER_percent'), False)
        expect('reference: post-hoc reference without an adopted decision', rule_reference(dict(official_ref, post_hoc=True), t/'ref.rttm', 'DER_percent', 'DER_percent'), False)
        expect('re-score: inside bound and tolerance', rule_rescore(20.321, 20.3215, 20.3, 0.002, 0.10), True)
        expect('re-score: outside the rounding bound', rule_rescore(20.321, 20.40, 20.3, 0.002, 0.10), False)
        expect('re-score: a bound wider than the tolerance cannot carry a PASS', rule_rescore(44.611, 44.74, 44.6, 0.136, 0.10), False)
        expect('re-score: re-scorer returned NaN', rule_rescore(20.32, float('nan'), 20.3, 0.07, 0.10), False)
        expect('re-score: published target missing (NaN)', rule_rescore(25.0, 25.0, float('nan'), 0.07, 0.10), False)
        expect('re-score: rounding bound NaN', rule_rescore(20.32, 20.39, 20.3, float('nan'), 0.10), False)
        cards_none = 'No model is BASELINE READY.'
        banner = '**No model is BASELINE READY.** Readiness is computed.\n\n'
        expect('consistency: nothing ready, said so, nothing frozen', rule_consistency(cards_none, [], [], {}, {}, {}), True)
        expect('consistency: cards claim readiness that is not computed', rule_consistency('community — BASELINE READY', [], [], {}, {}, {}), False)
        expect('consistency: a READY model whose card does not say so', rule_consistency(cards_none, ['community'], ['community'], {}, {'c1': 'PASS'}, {'community': ['c1']}), False)
        expect('consistency: frozen models differ from READY models', rule_consistency(cards_none, [], ['dicow'], {}, {}, {}), False)
        expect('consistency: frozen PASS is PROVISIONAL in the master table', rule_consistency(cards_none, [], [], {'dicow': ['c2']}, {'c2': 'PROVISIONAL'}, {}), False)
        expect('consistency: a card heading claims READY for a model that is not READY', rule_consistency('### dicow — BASELINE READY\nNo model is BASELINE READY', [], [], {}, {}, {}), False)
        expect('consistency: READY model with a non-PASS scope condition', rule_consistency('community — BASELINE READY', ['community'], ['community'], {}, {'c1': 'PASS', 'c3': 'PROVISIONAL'}, {'community': ['c1', 'c3']}), False)
        for label, card in [('heading with a colon', '## DiCoW v3.3: BASELINE READY (8 conditions)'), ('heading with an en dash', '## DiCoW v3.3 – BASELINE READY'),
                            ('heading in title case', '## DiCoW v3.3 — Baseline Ready'), ('model name in bold', '## **DiCoW** — BASELINE READY'),
                            ('hyphenated', '## DiCoW v3.3 — BASELINE-READY'), ('claim in body text', '## DiCoW v3.3\n- Status: BASELINE READY for AMI.'),
                            ('claim in a table', '| DiCoW | BASELINE READY | 8 Strict PASS |'), ('claim nobody can be attributed to', 'Status: BASELINE READY')]:
            expect(f'consistency: card claims READY for a non-ready model ({label})', rule_consistency(banner + card, [], [], {}, {}, {}), False)
        expect('consistency: card says "8 Strict PASS" while the master table has none', rule_consistency(banner + '## DiCoW v3.3 — 8 Strict PASS', [], [], {'dicow': []}, {'dicow-1': 'PROVISIONAL'}, {}), False)
        expect('consistency: card Strict PASS count equal to the master table', rule_consistency(banner + '## DiCoW v3.3 — 1 Strict PASS', [], [], {}, {'dicow-1': 'PASS'}, {}), True)
        expect('consistency: READY model with nothing frozen', rule_consistency('community — BASELINE READY', ['community'], ['community'], {'community': []}, {'c1': 'PASS', 'c2': 'PASS'}, {'community': ['c1', 'c2']}), False)
        expect('consistency: frozen manifest freezes 1 of 6 approved conditions', rule_consistency('community — BASELINE READY', ['community'], ['community'], {'community': ['c1']}, {f'c{i}': 'PASS' for i in range(1, 7)}, {'community': [f'c{i}' for i in range(1, 7)]}), False)
        expect('consistency: natural card wording for a READY model', rule_consistency('## pyannote Community-1 — BASELINE READY', ['community'], ['community'], {'community': ['c1']}, {'c1': 'PASS'}, {'community': ['c1']}), True)
        expect('consistency: "no model is READY" while one is', rule_consistency('## pyannote Community-1 — BASELINE READY\nNo model is BASELINE READY.', ['community'], ['community'], {'community': ['c1']}, {'c1': 'PASS'}, {'community': ['c1']}), False)
        saved = globals().get('frozen')
        frozen = {'baselines': {'community': {'conditions': {'c1': dict(dataset='AMI test', condition='sdm', status='PASS'),
                                                             'c2': dict(dataset='AMI test', condition='sdm, word-level reference', status='PASS')}}}}
        expect('condition status: two frozen PASS conditions match: still approved scope (blocks the exit code)', (condition_status('community', 'AMI test', 'sdm') == 'PASS', []), True)
        expect('condition status: no match is outside', (condition_status('community', 'RAMC') is None, []), True)
        frozen = saved
    result = dict(run=time.strftime('%Y-%m-%d %H:%M:%S'), tool_sha256=sha(__file__), cases=cases, all_caught=all(c['caught'] for c in cases))
    out = base/'evidence/inputs'/f"acceptance-negative-tests-{time.strftime('%Y%m%d-%H%M')}.json"
    out.write_text(json.dumps(result, indent=1)+'\n')
    for c in cases:
        print(('ok    ' if c['caught'] else 'MISSED')+f" {c['case']}: expected {'pass' if c['expected_ok'] else 'FAIL'}, got {'pass' if c['got_ok'] else 'FAIL'} {c['problems'][:1]}")
    print(f"{sum(c['caught'] for c in cases)}/{len(cases)} cases as expected; wrote {out}")
    sys.exit(0 if result['all_caught'] else 1)


if '--negative-tests' in sys.argv:
    negative_tests()
blob = lambda p: hashlib.sha1(b'blob %d\0' % Path(p).stat().st_size + Path(p).read_bytes()).hexdigest()
frozen = json.loads((base/'research_baseline/BASELINES_FROZEN.json').read_bytes())
hub, direct = (json.loads((base/f'locks/{n}.json').read_bytes()) for n in ('hub', 'direct'))
report = dict(started=time.strftime('%Y-%m-%d %H:%M:%S'), checks={})
failures = []


def check(name, ok, scope='approved', **detail):
    """scope 'approved': the check concerns a BASELINE READY condition or the package itself; 'outside': a condition of a READY
    model that is not Strict PASS (reported, never hidden, but not part of the approved baseline)."""
    report['checks'][name] = dict(ok=bool(ok), scope=scope, **detail)
    if not ok:
        failures.append(name)
    print(('ok    ' if ok else 'FAIL  ')+f'[{scope}] '+name, json.dumps(detail)[:220], flush=True)




# 1. frozen hashes
check('runner', sha(base/frozen['runner']['path']) == frozen['runner']['sha256'])
for model, b in frozen['baselines'].items():
    bad = [s for s, h in b['scripts'].items() if sha(base/s) != h]
    check(f'{model}: scripts', not bad, scripts=len(b['scripts']), changed=bad)
    bad = [e for e, v in b['environments'].items() if sha(base/v['lock']) != v['sha256']]
    check(f'{model}: lock files', not bad, locks=len(b['environments']), changed=bad)
v = frozen['verification']
for group in ('fresh_sample', 'reuse', 'restored_inputs'):
    ok, problems = rule_listed_files(v.get(group, {}), base)
    check(f'verification evidence: {group} files', ok, files=len(v.get(group, {})), problems=problems[:5])
# the content of every listed fresh-sample file: current tool version, every frozen model present, exit 0, identical
# (2026-11-29: models are approved one at a time, so each listed file is checked for the frozen models it contains, every one
# of which must pass; a file containing none of them fails; and every frozen model must be covered by a passing file.)
fresh_tool = sha(base/'tools/fresh_sample_check.py')
covered = set()
for f in v.get('fresh_sample', {}):
    if (base/f).is_file():
        evidence = json.loads((base/f).read_bytes())
        present = [m for m in frozen['baselines'] if m in evidence.get('models', {})]
        ok, problems = rule_fresh_sample(evidence, fresh_tool, present or list(frozen['baselines']))
        covered |= set(present) if ok else set()
        check(f'verification evidence: fresh sample content {Path(f).name}', ok, models=present, problems=problems[:6])
uncovered = [m for m in frozen['baselines'] if m not in covered]
check('verification evidence: every frozen model has a passing fresh sample', not uncovered, uncovered=uncovered)

# 1b. source trees: HEAD at the pinned commit; every edited tracked file equals the commit's file plus a sequence of the
#     documented patches in patches/ (the local changes the cards list); nothing else changed
import itertools, tempfile
TREES = dict(community=['community'], diarizen=['diarizen'], dixtral=['dixtral'], lseend=['lseend'],
             dicow=['ts-asr', 'ts-asr-cuda-ctc', 'ts-asr-compact-ctc'])
PATCHES = {p: [l[6:].strip() for l in p.read_text().splitlines() if l.startswith('+++ b/')] for p in sorted((base/'patches').glob('*.patch'))}
for model, trees in TREES.items():
    if model not in frozen['baselines']:  # only frozen (computed READY) baselines are checked; the others are not part of the package
        continue
    commit = frozen['baselines'][model]['source']['commit']
    for tree in trees:
        folder = r/'src'/tree
        head = subprocess.check_output(['git', '-C', str(folder), 'rev-parse', 'HEAD'], text=True).strip()
        edited = [l[3:] for l in subprocess.check_output(['git', '-C', str(folder), 'status', '--porcelain', '--untracked-files=no'], text=True).splitlines()]
        explained = {}
        for path in edited:
            candidates = [patch for patch, targets in PATCHES.items() if path in targets]
            current = (folder/path).read_bytes()
            for size in range(1, len(candidates)+1):
                for order in itertools.permutations(candidates, size):
                    with tempfile.TemporaryDirectory() as tmp:
                        target = Path(tmp)/path
                        target.parent.mkdir(parents=True)
                        target.write_bytes(subprocess.check_output(['git', '-C', str(folder), 'show', f'{commit}:{path}']))
                        if all(subprocess.run(['patch', '-s', '-p1', '-d', tmp, '-i', str(patch)], capture_output=True).returncode == 0 for patch in order) \
                                and target.read_bytes() == current:
                            explained[path] = [patch.name for patch in order]
                            break
                if path in explained:
                    break
        check(f'{model}: source tree src/{tree} @ {commit[:8]}', head == commit and len(explained) == len(edited),
              head=head[:12], edited=edited, documented_patches=explained, unexplained=[p for p in edited if p not in explained])

# 1b'. DiCoW's measurement path (user directive 2026-11-28 §9 DiCoW): the official installations a and b are EXPORTED copies of the
#     pinned commit (git archive, no .git), so every file the commit lists must equal its blob, and nothing else may be there but
#     the bytecode Python writes (__pycache__), as tools/dicow_official_tree_check.py checks before each decode. The segment
#     driver's overlays (PROTOCOL.md: lhotse and its missing dependencies at the DiCoW lock's versions, and the checkpoint-type
#     allowlist shim) must hold exactly those distributions, each at the version of locks/environments/dicow-official-torch270.txt,
#     and the shim equal to its committed copy (locks/dicow-diarizen-driver-overlay-sitecustomize.py).
EXPORTED = dict(dicow=['ts-asr-pristine-4f100c039dd1', 'ts-asr-pristine-4f100c039dd1-b'])
OVERLAYS = dict(dicow=['dicow-diarizen-driver-overlay-a', 'dicow-diarizen-driver-overlay-b'])
for model, trees in EXPORTED.items():
    if model not in frozen['baselines']:
        continue
    source = frozen['baselines'][model]['source']
    listing = dict(reversed(l.split('\t', 1)) for l in subprocess.check_output(
        ['git', '-C', str(r/'src'/source['key']), 'ls-tree', '-r', source['commit']], text=True).splitlines())
    for tree in trees:
        folder = r/'src'/tree
        present = {str(f.relative_to(folder)) for f in folder.rglob('*') if f.is_file() or f.is_symlink()}
        differing = sorted(path for path, meta in listing.items() if not (folder/path).is_file() or (folder/path).is_symlink()
                           or blob(folder/path) != meta.split()[2])
        extra = sorted(f for f in present - set(listing) if '__pycache__' not in Path(f).parts)
        check(f'{model}: exported official tree src/{tree} @ {source["commit"][:8]}', bool(listing) and not differing and not extra,
              files=len(listing), differing=differing[:5], extra=extra[:5])
for model, overlays in OVERLAYS.items():
    if model not in frozen['baselines']:
        continue
    import importlib.metadata as metadata
    lock = dict(l.lower().replace('_', '-').split('==', 1) for l in (base/'locks/environments/dicow-official-torch270.txt').read_text().splitlines()
                if '==' in l and not l.startswith('#'))
    shim = (base/'locks/dicow-diarizen-driver-overlay-sitecustomize.py').read_bytes()
    for overlay in overlays:
        folder = r/'env'/overlay
        found = {d.metadata['Name'].lower().replace('_', '-'): d.version for d in metadata.distributions(path=[str(folder)])}
        wrong = {n: [v, lock.get(n)] for n, v in found.items() if lock.get(n) != v}
        same_shim = (folder/'sitecustomize.py').is_file() and (folder/'sitecustomize.py').read_bytes() == shim
        check(f'{model}: segment-driver overlay {overlay}', set(found) == {'lhotse', 'audioread', 'click', 'cytoolz', 'lilcom', 'toolz'}
              and not wrong and same_shim, distributions=sorted(f'{n}=={v}' for n, v in found.items()), not_at_lock_version=wrong, shim_equal=same_shim)

# 1c. (audit remediation) sample-level direct official checks no longer accept a condition: a deviation is resolved only by
#     whole-condition evidence, which tools/results.py requires before a condition can be PASS (AUDIT_PROVISIONAL); section 6
#     checks that every approved condition is PASS.

# 2. checkpoint files
for model, b in frozen['baselines'].items():
    for key, spec in b['checkpoints'].items():
        if key in direct:
            path = r/'models'/key
            check(f'{model}: checkpoint {key}', path.is_file() and sha(path) == direct[key]['sha256'])
            continue
        folder, missing, bad, weights = r/'models'/key, [], [], 0
        for name, f in spec['files'].items():
            path = folder/name
            if not path.is_file():
                missing.append(name)
                continue
            if path.stat().st_size != f['bytes'] or (sha(path) != f['sha256'] if 'sha256' in f else blob(path) != f['blob']):
                bad.append(name)
            weights += f['bytes'] > 1_000_000
        large_missing = [n for n in missing if spec['files'][n]['bytes'] > 1_000_000]
        check(f'{model}: checkpoint {key} @ {spec["revision"][:8]}', not bad and not large_missing,
              files=len(spec['files']), weight_files_verified=weights, mismatched=bad, missing_small=missing if not large_missing else [], missing_large=large_missing)

# 3. environments against their lock files
PROBE = 'import importlib.metadata as m, json; print(json.dumps(sorted({(d.metadata["Name"].lower().replace("_", "-"), d.version) for d in m.distributions()})))'
for model, b in frozen['baselines'].items():
    for env, spec in b['environments'].items():
        python = Path('/dev/shm')/env/'venv/bin/python' if env.startswith('dixtral-torch210') else r/'env'/env/'bin/python'
        lock = {tuple(l.lower().replace('_', '-').split('==', 1)) for l in (base/spec['lock']).read_text().splitlines()
                if '==' in l and not l.startswith('#')}
        installed = {tuple(x) for x in json.loads(subprocess.check_output([str(python), '-c', PROBE], text=True))}
        check(f'{model}: environment {env}', lock == installed, lock_entries=len(lock), only_lock=sorted(lock-installed)[:5], only_installed=sorted(installed-lock)[:5])

# 4. stored results: the runners' own verification, then the two re-scorings no runner performs. Every re-scored folder is also
#    checked for coverage (rule_coverage: scored recording ids = the reference roster) and for the provenance of its reference
#    (rule_reference): a reference file must be byte-identical to a file of a pinned official repository at its locked commit
#    (git blob, locks/sources.json), or be named by its SHA-256 in an ADOPTED post-hoc decision
#    (research_baseline/post_hoc_decisions.json). A reference the runner wrote or hashed itself has no provenance and fails.
BLOBS = {}
for key, spec in json.loads((base/'locks/sources.json').read_bytes()).items():
    listed = subprocess.run(['git', '-C', str(r/'src'/key), 'ls-tree', '-r', spec['commit']], capture_output=True, text=True)
    for line in listed.stdout.splitlines() if listed.returncode == 0 else []:
        meta, path = line.split('\t', 1)
        BLOBS.setdefault(meta.split()[2], f"{spec['url']}@{spec['commit'][:12]}:{path}")
ADOPTED = [d for d in json.loads((base/'research_baseline/post_hoc_decisions.json').read_bytes())['decisions'] if d.get('adopted') is True]
# References whose official provenance an INDEPENDENT re-audit verified file by file and recorded itself
# (audit/reaudit-*/reference_registry.json: {"<sha256>": {"source": <official URL@revision:path>, "derivation": ...}}). The
# implementing session never writes these files, so a reference is still never accepted on its runner's own word.
AUDITED_REFERENCES = {}
for _registry in sorted((base/'audit').glob('reaudit-*/reference_registry.json')):
    for _digest, _entry in json.loads(_registry.read_bytes()).get('references', {}).items():
        if isinstance(_entry, dict) and _entry.get('source') and _entry.get('derivation'):
            AUDITED_REFERENCES[_digest] = dict(_entry, registry=str(_registry.relative_to(base)))


def provenance(path, dataset):
    """The registered provenance of a reference file (rule_reference's first argument), or None."""
    digest = sha(path)
    if blob(path) in BLOBS:
        return dict(sha256=digest, source=BLOBS[blob(path)], post_hoc=False)
    for decision in ADOPTED:
        if any(dataset.startswith(d) for d in decision.get('datasets', [])) and digest in json.dumps(decision):
            return dict(sha256=digest, source=decision.get('score_independent_evidence', ''), post_hoc=True, post_hoc_decision=decision['id'])
    if digest in AUDITED_REFERENCES:
        entry = AUDITED_REFERENCES[digest]
        return dict(sha256=digest, source=f"{entry['source']} ({entry['derivation']}; {entry['registry']})", post_hoc=False)
    return None


def reference_and_coverage(name, scope, dataset, references, scored, roster):
    """One rule_coverage check and one rule_reference check (over every reference file) for a re-scored folder."""
    ok, problems = rule_coverage(scored, roster)
    check(f'{name}: coverage', ok, scope=scope, scored=len(scored), roster=len(roster), problems=problems[:3])
    failed = {}
    for f in references:
        ok, problems = rule_reference(provenance(f, dataset), f, 'DER_percent', 'DER_percent')
        if not ok:
            failed[str(f)] = problems[:1]
    check(f'{name}: reference provenance', references and not failed, scope=scope, files=len(references), failing=len(failed),
          first=dict(list(failed.items())[:1]))


for model in frozen['baselines']:
    done = subprocess.run(['python3', 'tools/results.py', '--model', model], cwd=base, capture_output=True, text=True)
    check(f'{model}: results.py verification', done.returncode == 0, tail=done.stderr.strip().splitlines()[-1:] if done.returncode else [])

reproduce = subprocess.check_output(['python3', 'tools/reproduce.py', 'diarizen', '--dry-run'], cwd=base, text=True, stderr=subprocess.DEVNULL)
folders = sorted({Path(a) for line in reproduce.splitlines() if 'recipes/ami.py' in line for a in shlex.split(line[2:])
                  if a.startswith(str(r/'outputs')) and Path(a).is_dir()})
sys.path.insert(0, str(base/'tools'))
from diarization_score_files import diarizen_score_file  # the score file the result tables read
for folder in folders:
    command = json.loads((folder/'command.json').read_bytes()) if (folder/'command.json').is_file() else [None, None, 'diarizen', 'sdm']
    mode = command[3]
    corpus = {'voxconverse': None, 'nsf': None}.get(mode, r/'data/diarization-benchmarks'/mode)
    ref = {'voxconverse': folder/'reference.txt', 'nsf': r/'data/diarizen-nsf-reference/rttm'}.get(
        mode, corpus/'rttm' if mode in ('msdwild', 'ramc') else
        r/'src/diarizen/recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test'/{'sdm': 'AMI', 'aishell4': 'AISHELL4', 'alimeeting': 'AliMeeting'}.get(mode, '')/'rttm')
    done = subprocess.run([str(r/'env/diarizen-gpu/bin/python'), str(r/'src/diarizen/dscore/score.py'), '-r', str(ref), '-s',
                           *map(str, sorted(folder.glob('*.rttm'))), '--collar', '0', '--n_digits', '15'], capture_output=True, text=True)
    if done.returncode:
        check(f'diarizen: dscore re-score {folder.name}', False, mode=mode, reference=str(ref), error=done.stderr.strip().splitlines()[-1:])
        continue
    stored_file = diarizen_score_file(folder, mode, base)
    stored = stored_file.read_text()
    overall = lambda text: next((l.split()[3] for l in text.splitlines() if 'OVERALL' in l), None)
    new, old = overall(done.stdout), overall(stored)
    digits = len(old.split('.')[1]) if old and '.' in old else 0
    # the scored metric (DER) at the precision the stored file was written with; dscore's auxiliary columns drift in the 15th digit
    dataset = {'sdm': 'AMI SDM', 'alimeeting': 'AliMeeting', 'aishell4': 'AISHELL-4', 'nsf': 'NOTSOFAR-1', 'msdwild': 'MSDWild', 'ramc': 'RAMC',
               'voxconverse': 'VoxConverse'}[mode]
    scored = condition_status('diarizen', dataset, '4-speaker' if command[2] == 'diarizen-v2' else '2-speaker')
    ref_files = sorted(Path(ref).glob('*.rttm')) if Path(ref).is_dir() else [Path(ref)]
    roster = sorted({l.split()[1] for f in ref_files for l in f.read_text().splitlines() if l.startswith('SPEAKER')})
    reference_and_coverage(f'diarizen: {folder.name}', 'approved' if scored == 'PASS' else 'outside', dataset, ref_files,
                           [p.stem for p in sorted(folder.glob('*.rttm'))], roster)
    check(f'diarizen: dscore re-score {folder.name}', old is not None and new is not None and round(float(new), digits) == float(old),
          scope='approved' if scored == 'PASS' else 'outside', DER=[new, old], digits=digits, score_file=stored_file.name, condition_status=scored)

RESCORE = r'''
import json, sys
from pathlib import Path
from pyannote.core import Annotation, Segment, Timeline
from pyannote.database.util import load_rttm, load_uem
from pyannote.metrics.diarization import DiarizationErrorRate
folder = Path(sys.argv[1])
uem = load_uem(str(folder/'protocol/test.uem'))
metric = DiarizationErrorRate(collar=0.0, skip_overlap=False)
hyp_dir, = folder.glob('*/rttm')
for path in sorted(hyp_dir.glob('*.rttm')):
    uri = path.stem
    ref = load_rttm(str(folder/'protocol/truth'/(uri+'.rttm'))).get(uri, Annotation(uri=uri))
    hyp = load_rttm(str(path)).get(uri, Annotation(uri=uri))
    metric(ref, hyp, uem=uem[uri])
segments = sum(len(load_rttm(str(p)).get(p.stem, Annotation(uri=p.stem))) for p in hyp_dir.glob('*.rttm'))
total = metric.accumulated_['total']
# every RTTM boundary is rounded to 1 ms: each segment moves by at most 1 ms in total, which can count as both a miss and a
# false alarm, so the re-score may differ from the in-memory benchmark by at most 2 * segments * 1 ms / total
print(json.dumps(dict(files=len(list(hyp_dir.glob('*.rttm'))), DER_percent=100*abs(metric), segments=segments,
                      rounding_bound_percent=100*2*segments*0.001/total, uris=sorted(p.stem for p in hyp_dir.glob('*.rttm')),
                      roster=sorted(uem))))
'''
KEYWORDS = {'sdm': ('AMI test', 'sdm'), 'ihm': ('AMI test', 'ihm'), 'aishell4': ('AISHELL-4', None), 'voxconverse': ('VoxConverse', None),
            'msdwild': ('MSDWild', None), 'ramc': ('RAMC', None), 'alimeeting-channel1': ('AliMeeting', None), 'ava-excerpts': ('AVA-AVD', None)}
for name in ('sdm', 'ihm', 'aishell4', 'voxconverse', 'msdwild', 'ramc', 'alimeeting-channel1', 'ava-excerpts'):
    scope = 'approved' if condition_status('community', *KEYWORDS[name]) == 'PASS' else 'outside'
    for folder in (r/'outputs'/f'community-benchmark-{name}', r/'outputs'/f'community-benchmark-independent-{name}'):
        if not (folder/'score.json').is_file():
            continue
        stored = json.loads((folder/'score.json').read_bytes())['DER_percent']
        try:
            again = json.loads(subprocess.check_output([str(r/'env/community/bin/python'), '-c', RESCORE, str(folder)], text=True, stderr=subprocess.DEVNULL))
        except subprocess.CalledProcessError as error:
            check(f'community: DER re-score {folder.name}', False, scope=scope, error=str(error)[:120])
            continue
        # the benchmark scores in memory; the RTTM it writes keeps 3 decimals of every boundary
        csv_file, = folder.glob('*.SpeakerDiarization.Benchmark.test.csv')
        total_row = [l for l in csv_file.read_text().splitlines() if l.startswith('TOTAL,')][0]
        record = json.loads((folder/'score.json').read_bytes())
        check(f'community: benchmark CSV {folder.name}', sha(csv_file) == record['csv_sha256'] and float(total_row.split(',')[1]) == stored,
              scope=scope, total=float(total_row.split(',')[1]), stored=stored)
        published = next((float(c['metrics']['DER_percent']['published']) for c in frozen['baselines'].get('community', {}).get('conditions', {}).values()
                          if c['dataset'].startswith(KEYWORDS[name][0]) and (KEYWORDS[name][1] is None or KEYWORDS[name][1] in c['condition'])), None)
        ok, problems = rule_rescore(stored, again['DER_percent'], published if published is not None else float('nan'), again['rounding_bound_percent'], 0.10)
        check(f'community: DER re-score {folder.name}', ok, scope=scope, stored=stored, rescored=again['DER_percent'], published=published,
              bound=again['rounding_bound_percent'], files=again['files'], problems=problems)
        reference_and_coverage(f'community: {folder.name}', scope, KEYWORDS[name][0], sorted((folder/'protocol/truth').glob('*.rttm')),
                               again['uris'], again['roster'])

# 4c. the Dixtral launcher control (audit/asr M6): every rank decoded by the official command, exit 0, in its own folder, after its
#     inputs were written (rule_both_sides), and the ranks together decode every recording of the condition once (rule_coverage)
for f in sorted((base/'evidence/inputs').glob('dixtral-launcher-control-*.json')):
    control = json.loads(f.read_bytes())
    scope = 'approved' if condition_status('dixtral', 'LibriSpeechMix') == 'PASS' else 'outside'
    for rank in control['ranks']:
        attempt = Path(rank.get('attempt', ''))
        record = dict(official=dict(rank.get('official', {}), returncode=None if rank.get('failed') else 0, interpreter_evidence=str(attempt/'runtime.json')),
                      modified=rank.get('modified', {}),
                      started_unix=(attempt/'reference.jsonl.gz').stat().st_mtime if (attempt/'reference.jsonl.gz').is_file() else None)
        ok, problems = rule_both_sides(record)
        check(f'dixtral: launcher control {control["split"]} rank {rank["rank"]} both sides', ok, scope=scope, problems=problems[:3])
    decoded = [u for rank in control['ranks'] if not rank.get('failed')
               for u in json.loads((Path(rank['attempt'])/'completed.json').read_bytes())['transcript_sha256']]
    scored_run = r/'outputs'/control['scored_run']
    roster = [u for g in json.loads((scored_run/'score.json').read_bytes())['groups']
              for u in json.loads((scored_run/g['attempt']/'completed.json').read_bytes())['transcript_sha256']]
    ok, problems = rule_coverage(decoded, roster)
    check(f'dixtral: launcher control {control["split"]} coverage', ok, scope=scope, decoded=len(decoded), roster=len(roster), problems=problems[:3])

# 4d. DiCoW (amendment v3, independent re-audit DC-M3): every frozen DiCoW PASS re-verified from the stored official outputs: the
#     frozen records and per-session tables unchanged (SHA-256), the end-to-end evidence check of the verdict code
#     (tools/publish_protocol_audit.dicow_official_evidence: records, decode commands, logs, attempts, all_session_wer.csv,
#     segment driver, launcher), the frozen values equal to it, and every session's tcpWER (collar 5) re-scored from the stored
#     ref.json / tcp_wer_hyp.json with meeteval in the installation's own environment, equal to all_session_wer.csv and the totals.
DICOW_RESCORE = r"""
import csv, json, sys
from decimal import Decimal
from pathlib import Path
import meeteval
table = Path(sys.argv[1])
rows = {r['session_id']: r for r in csv.DictReader(table.open())}
errors = length = 0
differing = []
for s in sorted(rows):
    ref = meeteval.io.load(table.parent/'wer'/s/'ref.json')
    hyp = meeteval.io.load(table.parent/'wer'/s/'tcp_wer_hyp.json')
    if len(hyp) == 0:  # as the release's calc_wer does for an empty hypothesis (utils/general.create_dummy_seg_list)
        hyp = meeteval.io.SegLST([{'session_id': s, 'start_time': Decimal(0), 'end_time': Decimal(0), 'speaker': '', 'words': ''}])
    (_, res), = meeteval.wer.tcpwer(reference=ref, hypothesis=hyp, collar=5).items()
    errors, length = errors + res.errors, length + res.length
    if (res.errors, res.length) != (int(float(rows[s]['tcp_errors'])), int(float(rows[s]['tcp_length']))):
        differing.append(s)
print(json.dumps(dict(sessions=len(rows), errors=errors, length=length, differing=differing[:5], n_differing=len(differing))))
"""
DICOW_SESSION_RESCORE = r"""
import json, sys
from decimal import Decimal
from pathlib import Path
import meeteval
folder = Path(sys.argv[1])
ref, hyp = meeteval.io.load(folder/'ref.json'), meeteval.io.load(folder/'tcp_wer_hyp.json')
if len(hyp) == 0:
    hyp = meeteval.io.SegLST([{'session_id': folder.name, 'start_time': Decimal(0), 'end_time': Decimal(0), 'speaker': '', 'words': ''}])
(_, res), = meeteval.wer.tcpwer(reference=ref, hypothesis=hyp, collar=5).items()
print(json.dumps([res.errors, res.length]))
"""
if 'dicow' in frozen['baselines']:
    sys.path.insert(0, str(base/'tools'))
    from publish_protocol_audit import dicow_official_evidence, DICOW_INSTALLATIONS
    dicow_commit = frozen['baselines']['dicow']['source']['commit']
    for cid, cond in sorted(frozen['baselines']['dicow']['conditions'].items()):
        if cond['status'] != 'PASS':
            continue
        run, records = cond.get('official_run'), cond.get('official_records') or {}
        changed = sorted(f for f, h in records.items() if not (base/f).is_file() or sha(base/f) != h)
        evidence = dicow_official_evidence(run, dicow_commit) if run else dict(problems=['no official run frozen'])
        metric, = cond['metrics'].values()
        same = not evidence['problems'] and all(abs(float(metric[k]) - float(evidence[k])) < 1e-9 for k in ('a', 'b'))
        check(f'dicow: official evidence {run}', bool(records) and not changed and same, frozen_records=len(records), changed=changed[:3],
              problems=evidence['problems'][:4])
        for side, (env, _, _) in DICOW_INSTALLATIONS.items():
            tree_record = json.loads((base/'evidence/inputs'/f'dicow-official-tree-condition-{side}-{run}.json').read_bytes())
            done = subprocess.run([str(r/'env'/env/'bin/python'), '-I', '-c', DICOW_RESCORE, tree_record['official_all_session_wer']],
                                  capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
            got = json.loads(done.stdout.strip().splitlines()[-1]) if done.returncode == 0 and done.stdout.strip() else {}
            launcher = json.loads((base/'evidence/inputs'/f"dicow-launcher-batch{'-b' if side == 'b' else ''}-{run}.json").read_bytes())
            if launcher.get('needed') and launcher.get('identical_to_single_process') is not True:  # the 8-process session (re-audit P2A-M1)
                again = subprocess.run([str(r/'env'/env/'bin/python'), '-I', '-c', DICOW_SESSION_RESCORE, str(launcher.get('rescore_folder'))],
                                       capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
                counts = json.loads(again.stdout.strip().splitlines()[-1]) if again.returncode == 0 and again.stdout.strip() else None
                check(f'dicow: re-score of the 8-process session {run} {side}', counts == launcher.get('session_eight_process'),
                      rescored=counts, record=launcher.get('session_eight_process'), stderr=again.stderr[-300:] if again.returncode else '')
                session = launcher['batch_items'][0].split(':')[0]  # the mini decode's own files of that session against its own table
                mini_dir = next((Path(launcher['attempt'])/'decode').rglob(f'wer/{session}'), None)
                mini_table = next((Path(launcher['attempt'])/'decode').rglob('all_session_wer.csv'), None)
                own = subprocess.run([str(r/'env'/env/'bin/python'), '-I', '-c', DICOW_SESSION_RESCORE, str(mini_dir)], capture_output=True, text=True,
                                     env=dict(os.environ, CUDA_VISIBLE_DEVICES='')) if mini_dir else None
                own_counts = json.loads(own.stdout.strip().splitlines()[-1]) if own and own.returncode == 0 and own.stdout.strip() else None
                row = next((x for x in csv.DictReader(mini_table.open()) if x['session_id'] == session), None) if mini_table else None
                check(f'dicow: re-score of the launcher mini decode {run} {side}', bool(row) and own_counts == [int(float(row['tcp_errors'])), int(float(row['tcp_length']))],
                      rescored=own_counts, mini_table=[row['tcp_errors'], row['tcp_length']] if row else None)
            check(f'dicow: re-score {run} {side}', got.get('sessions') == len(tree_record['sessions']) and got.get('n_differing') == 0
                  and [got.get('errors'), got.get('length')] == [tree_record['tcp_errors'], tree_record['tcp_length']],
                  rescored=[got.get('errors'), got.get('length')], record=[tree_record['tcp_errors'], tree_record['tcp_length']],
                  differing=got.get('differing'), stderr=done.stderr[-300:] if done.returncode else '')

# 5. master-table rows of the frozen conditions
rows = {}
for row in csv.DictReader((base/'master_evaluation.csv').open()):
    rows.setdefault(row['condition_id'], {})[row['metric']] = row
changed = [(m, c, metric) for m, b in frozen['baselines'].items() for c, cond in b['conditions'].items() for metric, value in cond['metrics'].items()
           if (rows[c][metric]['environment_a_score'], rows[c][metric]['environment_b_score'], rows[c][metric]['status']) != (value['a'], value['b'], value['status'])]
check('master table: frozen conditions', not changed, conditions=sum(len(b['conditions']) for b in frozen['baselines'].values()),
      strict_pass=sum(len(b['strict_pass']) for b in frozen['baselines'].values()), changed=changed[:5])

# 6. consistency (audit remediation): cards, computed readiness, frozen manifest, master table and approved scope agree
import status_levels
conditions_by_id = {}
for row in csv.DictReader((base/'master_evaluation.csv').open()):
    conditions_by_id.setdefault(row['condition_id'], []).append(row)
master_status = {c: '+'.join(sorted({x['status'] for x in part})) for c, part in conditions_by_id.items()}
models_seen = sorted({part[0]['model'] for part in conditions_by_id.values()})
ready = [m for m in models_seen if status_levels.readiness(m, conditions_by_id)[0]]
scope_ids = {m: [c for c, part in conditions_by_id.items() if part[0]['model'] == m
                 and status_levels.in_scope(m, part[0]['dataset'], part[0]['evaluation_condition'])] for m in status_levels.SCOPE}
ok, problems = rule_consistency((base/'research_baseline/BASELINE_CARDS.md').read_text(), ready,
                                [m for m, b in frozen['baselines'].items() if b.get('ready') is True],
                                {m: b['strict_pass'] for m, b in frozen['baselines'].items()}, master_status, scope_ids)
check('consistency: cards, readiness, frozen manifest, master table, approved scope', ok, ready=ready, problems=problems[:8])
check('package: at least one BASELINE READY model', bool(ready), ready=ready)

approved = [f for f in failures if report['checks'][f]['scope'] == 'approved']
outside = [f for f in failures if report['checks'][f]['scope'] == 'outside']
report.update(finished=time.strftime('%Y-%m-%d %H:%M:%S'), failures=failures, failures_approved_scope=approved, failures_outside_scope=outside,
              passed=len(report['checks'])-len(failures), total=len(report['checks']))
target = base/'evidence/inputs'/f"acceptance-test-{time.strftime('%Y%m%d-%H%M')}.json"
target.write_text(json.dumps(report, indent=1)+'\n')
print(f"{report['passed']}/{report['total']} checks passed; approved-scope failures {len(approved)}, outside-scope failures {len(outside)} "
      f"(reported, not hidden: {outside}); wrote {target}")
sys.exit(1 if approved else 0)
