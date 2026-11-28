"""Minimal TFRecord/Event protobuf reader: print scalar summaries (tag, simple_value) from a tfevents file."""
import struct, sys, json

def varint(b, i):
    r = s = 0
    while True:
        c = b[i]; i += 1; r |= (c & 0x7F) << s; s += 7
        if c < 0x80: return r, i

def fields(b):
    i = 0
    while i < len(b):
        key, i = varint(b, i); f, w = key >> 3, key & 7
        if w == 0: v, i = varint(b, i)
        elif w == 1: v = b[i:i+8]; i += 8
        elif w == 2: n, i = varint(b, i); v = b[i:i+n]; i += n
        elif w == 5: v = b[i:i+4]; i += 4
        else: raise ValueError(w)
        yield f, w, v

out = {}
data = open(sys.argv[1], 'rb').read(); i = 0
while i < len(data):
    n = struct.unpack('<Q', data[i:i+8])[0]; rec = data[i+12:i+12+n]; i += 12 + n + 4
    for f, w, v in fields(rec):
        if f == 5 and w == 2:            # Event.summary
            for f2, w2, v2 in fields(v):
                if f2 == 1 and w2 == 2:  # Summary.value
                    tag = val = None
                    for f3, w3, v3 in fields(v2):
                        if f3 == 1: tag = v3.decode()
                        if f3 == 2 and w3 == 5: val = struct.unpack('<f', v3)[0]
                    if tag is not None and val is not None: out[tag] = val
print(json.dumps(out, indent=1))
