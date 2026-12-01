# Read-only: bytes of regular files resident in RAM (mincore) vs size; for tmpfs files the rest is in swap. Faults nothing in.
import ctypes, os, sys
libc = ctypes.CDLL('libc.so.6', use_errno=True)
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
PAGE, PROT_READ, MAP_SHARED = os.sysconf('SC_PAGE_SIZE'), 1, 1
for top in sys.argv[1:]:
    res = size = 0
    for d, _, files in os.walk(top):
        for n in files:
            p = os.path.join(d, n)
            if os.path.islink(p) or not os.path.isfile(p): continue
            s = os.path.getsize(p)
            if s == 0: continue
            size += s
            fd = os.open(p, os.O_RDONLY)
            try:
                a = libc.mmap(None, s, PROT_READ, MAP_SHARED, fd, 0)
                pages = (s + PAGE - 1) // PAGE
                vec = ctypes.create_string_buffer(pages)
                assert libc.mincore(a, s, vec) == 0, ctypes.get_errno()
                res += min(sum(b & 1 for b in vec.raw) * PAGE, s)
                libc.munmap(a, s)
            finally:
                os.close(fd)
    print(f'{top}: size {size/2**30:.2f} GiB, resident {res/2**30:.2f} GiB, not resident (tmpfs: in swap) {(size-res)/2**30:.2f} GiB', flush=True)
