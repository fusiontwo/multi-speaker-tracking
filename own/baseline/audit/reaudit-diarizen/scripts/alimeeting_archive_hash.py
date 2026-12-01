"""Read the official AliMeeting Test_Ali.tar.gz from stdin (streamed, nothing stored) and print, for every far-field WAV, the
sha256 of the whole member, of its RIFF data chunk (interleaved PCM) and of channel 0 alone (int16 little-endian). Usage: curl ... | python3 -I alimeeting_archive_hash.py <out.json>"""
import hashlib, json, struct, sys, tarfile
out = {}
with tarfile.open(fileobj=sys.stdin.buffer, mode='r|gz') as tar:
    for m in tar:
        if not (m.isfile() and m.name.startswith('Test_Ali/Test_Ali_far/audio_dir/') and m.name.endswith('.wav')):
            continue
        f = tar.extractfile(m)
        whole = hashlib.sha256(); pcm = hashlib.sha256(); ch0 = hashlib.sha256(); carry = b''
        def read(n):
            b = f.read(n); whole.update(b); return b
        hdr = read(12); assert hdr[:4] == b'RIFF' and hdr[8:12] == b'WAVE'
        fmt = None; data_bytes = 0
        while True:
            ch = read(8)
            if len(ch) < 8: break
            cid, size = ch[:4], struct.unpack('<I', ch[4:])[0]
            if cid == b'data':
                left = size
                while left:
                    b = read(min(left, 1 << 20))
                    if not b: break
                    pcm.update(b); left -= len(b); data_bytes += len(b)
                    buf = carry + b; frame = 2 * fmt[1]; usable = len(buf) - len(buf) % frame
                    view = memoryview(buf)[:usable]
                    ch0.update(view.cast('h')[::fmt[1]].tobytes())  # int16 samples of channel 0 (little-endian host)
                    carry = buf[usable:]
            else:
                body = read(size + (size & 1))
                if cid == b'fmt ': fmt = struct.unpack('<HHIIHH', body[:16])
        while read(1 << 20): pass
        assert not carry
        out[m.name] = dict(sha256=whole.hexdigest(), pcm_sha256=pcm.hexdigest(), channel0_sha256=ch0.hexdigest(), fmt=fmt, data_bytes=data_bytes)
        print(m.name, out[m.name]['sha256'], flush=True)
json.dump(out, open(sys.argv[1], 'w'), indent=1)
