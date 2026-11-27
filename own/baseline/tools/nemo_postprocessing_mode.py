"""Read the actual NeMo timestamps branch from its raw inference log."""
import re


def logged_bypass(log):
    modes = set(re.findall(r'(?:^|[\r\n])(Binarization|Post-processing):', log))
    if len(modes) != 1:
        raise ValueError(f'Expected one NeMo timestamp mode in the run log, found {sorted(modes)}')
    return modes == {'Binarization'}
