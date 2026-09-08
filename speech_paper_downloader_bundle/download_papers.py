#!/usr/bin/env python3
import argparse, json, os, ssl, sys, time, urllib.request, urllib.error, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "papers_manifest.json"

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124 Safari/537.36"

def looks_like_pdf(path: Path) -> bool:
    try:
        with path.open('rb') as f:
            return f.read(5) == b'%PDF-'
    except Exception:
        return False

def fetch(url: str, dest: Path, timeout: int, retries: int):
    req = urllib.request.Request(url, headers={
        'User-Agent': UA,
        'Accept': 'application/pdf,application/octet-stream;q=0.9,*/*;q=0.8',
        'Referer': url.split('/pdf/')[0] + '/' if '/pdf/' in url else url,
    })
    last = None
    for attempt in range(retries + 1):
        tmp = dest.with_suffix(dest.suffix + '.part')
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=ssl.create_default_context()) as r, tmp.open('wb') as out:
                ctype = (r.headers.get('Content-Type') or '').lower()
                total = 0
                while True:
                    chunk = r.read(1024 * 1024)
                    if not chunk: break
                    out.write(chunk); total += len(chunk)
            if looks_like_pdf(tmp):
                tmp.replace(dest)
                return True, f"ok ({dest.stat().st_size/1024/1024:.1f} MB)"
            # Occasionally servers send PDFs without the right content type; signature is decisive.
            snippet = tmp.read_bytes()[:200].decode('utf-8', errors='ignore') if tmp.exists() else ''
            tmp.unlink(missing_ok=True)
            return False, f"not a PDF (content-type={ctype or 'unknown'}; body={snippet[:80]!r})"
        except Exception as e:
            last = e
            tmp.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(1.5 * (attempt + 1))
    return False, f"download error: {last}"

def main():
    ap = argparse.ArgumentParser(description='Download the curated speech/sensor paper list and zip the PDFs.')
    ap.add_argument('--stage', type=int, choices=[1,2,3,4,5], help='Download only one stage.')
    ap.add_argument('--timeout', type=int, default=90)
    ap.add_argument('--retries', type=int, default=2)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--out', default='downloaded_papers')
    args = ap.parse_args()

    papers = json.loads(MANIFEST.read_text(encoding='utf-8'))
    if args.stage:
        papers = [p for p in papers if p['stage'] == args.stage]

    outroot = HERE / args.out
    outroot.mkdir(parents=True, exist_ok=True)
    failures, successes = [], []

    for idx, p in enumerate(papers, 1):
        folder = outroot / p['folder']
        folder.mkdir(parents=True, exist_ok=True)
        dest = folder / p['filename']
        print(f"[{idx:02d}/{len(papers):02d}] {p['short']} — {p['title']}")
        if args.dry_run:
            for u in p['urls']: print('   ', u)
            continue
        if dest.exists() and looks_like_pdf(dest):
            print('    already downloaded')
            successes.append((p, 'existing'))
            continue
        ok = False
        details = []
        for u in p['urls']:
            print('    trying:', u)
            good, msg = fetch(u, dest, args.timeout, args.retries)
            details.append(f"{u} -> {msg}")
            if good:
                print('    ', msg)
                successes.append((p, u)); ok = True; break
            print('    ', msg)
        if not ok:
            failures.append((p, details))

    if args.dry_run:
        return 0

    # Keep a filtered run from overwriting the status of the complete collection.
    status_name = 'DOWNLOAD_STATUS.md' if not args.stage else f'DOWNLOAD_STATUS_STAGE{args.stage}.md'
    status_path = outroot / status_name
    lines = [
        '# Download status', '',
        f"Scope: {'all stages' if not args.stage else f'stage {args.stage}'}", '',
        f'Success: {len(successes)}', f'Failed / landing-page only: {len(failures)}', ''
    ]
    if failures:
        lines += ['## Items needing manual access', '']
        for p, ds in failures:
            lines += [f"### {p['short']} — {p['title']}", p.get('note','')]
            lines += [f'- {d}' for d in ds]
            lines.append('')
    status_path.write_text('\n'.join(lines), encoding='utf-8')

    zipname = HERE / ('speech_sensor_papers.zip' if not args.stage else f'speech_sensor_papers_stage{args.stage}.zip')
    with zipfile.ZipFile(zipname, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        if args.stage:
            zip_paths = [outroot / p['folder'] / p['filename'] for p in papers]
            zip_paths.append(status_path)
        else:
            zip_paths = outroot.rglob('*')
        for path in zip_paths:
            if path.is_file() and (path == status_path or looks_like_pdf(path)):
                z.write(path, path.relative_to(outroot))
    print('\nDone.')
    print('PDF directory:', outroot)
    print('ZIP:', zipname)
    if failures:
        print(f'Note: {len(failures)} item(s) could not be fetched automatically; see {status_name}.')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
