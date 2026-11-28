"""Read a ZIP archive from stdin sequentially (nothing stored): MD5/SHA-256 of the whole archive, and for every .wav member the
sha256 of its RIFF data chunk (PCM) and its format. Members written with a data descriptor take their sizes from the central directory (tail of the archive, fetched by an HTTP
range request). Usage: curl ... | python3 -I zip_stream_hash.py <out.json> [<archive tail> <archive bytes>]"""
import hashlib, json, struct, sys, zlib
src = sys.stdin.buffer
md5, s256 = hashlib.md5(), hashlib.sha256()
def read(n):
    b = b''
    while len(b) < n:
        c = src.read(n - len(b))
        if not c: break
        b += c
    md5.update(b); s256.update(b); return b
CD = {}
if len(sys.argv) > 3:
    tail = open(sys.argv[2], 'rb').read(); total = int(sys.argv[3]); off0 = total - len(tail)
    e = tail.rfind(b'PK\x05\x06'); n = struct.unpack('<H', tail[e + 10:e + 12])[0]; cd_off = struct.unpack('<I', tail[e + 16:e + 20])[0]
    if cd_off == 0xFFFFFFFF or n == 0xFFFF:
        l = tail.rfind(b'PK\x06\x07', 0, e); z = struct.unpack('<Q', tail[l + 8:l + 16])[0] - off0
        n, _, cd_off = struct.unpack('<QQQ', tail[z + 32:z + 56])
    p = cd_off - off0
    for _ in range(n):
        assert tail[p:p + 4] == b'PK\x01\x02'
        crc, cs, us = struct.unpack('<III', tail[p + 16:p + 28]); fl_, el_, cl_ = struct.unpack('<HHH', tail[p + 28:p + 34])
        nm = tail[p + 46:p + 46 + fl_].decode('utf-8', 'replace'); ex = tail[p + 46 + fl_:p + 46 + fl_ + el_]
        q = 0
        while q < len(ex) and (us == 0xFFFFFFFF or cs == 0xFFFFFFFF):
            hid, hl = struct.unpack('<HH', ex[q:q + 4])
            if hid == 1:
                vals = list(struct.unpack('<%dQ' % (hl // 8), ex[q + 4:q + 4 + 8 * (hl // 8)]))
                if us == 0xFFFFFFFF: us = vals.pop(0)
                if cs == 0xFFFFFFFF: cs = vals.pop(0)
                break
            q += 4 + hl
        CD[nm] = (crc, cs, us); p += 46 + fl_ + el_ + cl_
out = {}
while True:
    sig = read(4)
    if sig != b'PK\x03\x04':
        break
    h = read(26)
    ver, flag, method, t, d, crc, csize, usize, fl, el = struct.unpack('<HHHHHIIIHH', h)
    name = read(fl).decode('utf-8', 'replace'); extra = read(el)
    if csize == 0xFFFFFFFF or usize == 0xFFFFFFFF:
        q = 0
        while q < len(extra):
            hid, hl = struct.unpack('<HH', extra[q:q + 4])
            if hid == 1: usize, csize = struct.unpack('<QQ', extra[q + 4:q + 20]); break
            q += 4 + hl
    zip64 = extra[:2] == b'\x01\x00'  # a zip64 extra field in the local header: 8-byte sizes in the descriptor
    if flag & 8:
        crc, csize, usize = CD[name]
    is_wav = name.endswith('.wav') and '__MACOSX' not in name and not name.rsplit('/', 1)[-1].startswith('._')  # skip AppleDouble files
    dec = zlib.decompressobj(-15) if method == 8 else None
    assert method in (0, 8), (name, method)
    left = csize; crc_run = 0; content = hashlib.sha256(); pcm = hashlib.sha256(); hdr = b''; state = dict(stage='hdr', need=12, chunk=None, left=0)
    buf = b''
    def feed(data):
        global buf
        buf += data
        while True:
            if state['stage'] == 'hdr':
                if len(buf) < 12: return
                assert buf[:4] == b'RIFF' and buf[8:12] == b'WAVE'; buf = buf[12:]; state['stage'] = 'chunk'
            elif state['stage'] == 'chunk':
                if len(buf) < 8: return
                cid, size = buf[:4], struct.unpack('<I', buf[4:8])[0]; buf = buf[8:]
                state.update(stage='data' if cid == b'data' else 'skip', left=size + (size & 1 if cid != b'data' else 0), cid=cid, body=b'')
            elif state['stage'] in ('data', 'skip'):
                take = buf[:state['left']]; buf = buf[len(take):]; state['left'] -= len(take)
                if state['stage'] == 'data': pcm.update(take)
                elif state['cid'] == b'fmt ': state['body'] += take
                if state['cid'] == b'fmt ' and state['left'] == 0: state['fmt'] = struct.unpack('<HHIIHH', state['body'][:16])
                if state['left'] == 0: state['stage'] = 'chunk'
                if not buf: return
    while left:
        b = read(min(left, 1 << 20)); left -= len(b)
        if not b: raise EOFError(name)
        u = dec.decompress(b) if dec else b
        crc_run = zlib.crc32(u, crc_run)
        if is_wav:
            content.update(u); feed(u)
    if dec:
        u = dec.flush(); crc_run = zlib.crc32(u, crc_run)
        if is_wav: content.update(u); feed(u)
    if flag & 8:
        sig2 = read(4)
        rest = (20 if zip64 else 12) if sig2 == b'PK\x07\x08' else ((16 if zip64 else 8))
        read(rest)
    if is_wav:
        out[name] = dict(crc32_ok=crc_run == crc, sha256=content.hexdigest(), pcm_sha256=pcm.hexdigest(), fmt=state.get('fmt'))
        print(name, out[name]['crc32_ok'], flush=True)
while read(1 << 20): pass
json.dump(dict(md5=md5.hexdigest(), sha256=s256.hexdigest(), members=out), open(sys.argv[1], 'w'), indent=1)
print('md5', md5.hexdigest())
