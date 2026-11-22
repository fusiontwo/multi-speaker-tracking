"""Read Seeed board geometry and verify PCM ordering against independent RSL directions."""
import hashlib
import io
import itertools
import json
from pathlib import Path
import re
import tarfile
from xml.etree import ElementTree
import zlib
from zipfile import ZipFile

import numpy as np
import requests
import soundfile as sf
from scipy.signal import stft

from evaluation.io import digest

META = Path('docs/sources/original_assets_20261122')
ROOT = Path('results/metrics/respeaker_geometry')
URL = 'https://zenodo.org/api/records/4925958/files/RSL2019.tar.gz/content'
PAIRS = list(itertools.combinations(range(4),2))
SIZE = 32*1024**2
# RSL authors' photographed top-side layout labels + both USB jack and headphone
# jack as physical fiducials. Original Seeed board designators differ from labels.
DESIGNATORS = ['MIC13','MIC8','MIC10','MIC11']


def geometry():
    with ZipFile(META/'respeaker_schematic.zip') as board:
        raw = board.read('ReSpeaker Mic Array v2.0.1.brd')
    elements = {e.get('name'):e for e in ElementTree.fromstring(raw).findall('.//elements/element')}
    if float(elements['J1'].get('y')) >= 0 or float(elements['J1'].get('x')) >= 0:
        raise ValueError('Board USB reference changed')
    if any(elements[m].get('value') != 'MP34DT01' for m in DESIGNATORS):
        raise ValueError('Unexpected microphone parts')
    board_xy = np.array([[float(elements[m].get(k)) for k in ('x','y')] for m in DESIGNATORS]) / 1000
    # The data producer labels the bottom edge azimuth zero and the right edge 90 degrees.
    xyz = np.column_stack((-board_xy[:,1],board_xy[:,0],np.zeros(4)))
    return xyz - xyz.mean(0),hashlib.sha256(raw).hexdigest()


def measure(wave, fs):
    if fs != 48000 or wave.shape[1] != 4:
        raise ValueError('Expected original four-channel 48 kHz RSL audio')
    _,_,spec = stft(wave.T,fs,nperseg=2048,noverlap=1024,boundary=None,padded=False)
    bins = np.fft.rfftfreq(2048,1/fs)
    use = (bins>=300)&(bins<=4000)
    energy = (abs(spec[:,use])**2).mean(axis=(0,1))
    frames = energy >= np.median(energy)
    values = []
    for i,j in PAIRS:
        cross = spec[i]*spec[j].conj()
        weighted = np.zeros(len(bins),dtype=complex)
        selected = cross[use][:,frames]
        weighted[use] = (selected/np.maximum(abs(selected),1e-14)).mean(axis=1)
        # Zero padding samples the continuous GCC at 1/16 sample resolution.
        cc = np.fft.irfft(weighted,n=2048*16)
        lim = 12*16
        lags = np.arange(-lim,lim+1)
        values.append(float(lags[np.argmax(cc[lags % len(cc)])]/16))
    return np.array(values)


def expected(xyz, angle, distance, fs=48000):
    theta = np.deg2rad(angle)
    src = np.array([np.cos(theta),np.sin(theta),0])*distance
    offsets = np.linalg.norm(xyz-src,axis=1)*fs/343.
    return np.array([offsets[i]-offsets[j] for i,j in PAIRS])


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    xyz, board_sha = geometry()
    spec = dict(board_sha256=board_sha,image_sha256=digest(META/'rsl_author_array.png'),
                raw_board_designators=DESIGNATORS,physical_xyz_m=xyz.tolist(),
                design_archive='https://files.seeedstudio.com/products/107990053/ReSpeakerMicArrayv2.0.1Schematic.zip',
                original_layout='https://bidishasharma.github.io/RSL2019/images/RSL2019Github.png',
                order_check='First 32 MiB of the published archive, all complete speech WAVs from speakers other than F001. SHA256(member path) parity splits ordering calibration from independent check. Enumerate 24 permutations; accept if held-out median absolute error is <=1.5 samples and ranks first with at least 0.25 samples separation from the runner-up. Check the direct-channel convention separately.',
                acquisition_prefix_bytes=SIZE,code_sha256=digest(__file__))
    (ROOT/'protocol.json').write_text(json.dumps(spec,indent=2)+'\n')
    resp = requests.get(URL,headers={'Range':f'bytes=0-{SIZE-1}'},timeout=(20,150))
    resp.raise_for_status()
    if resp.headers.get('Content-Range') != f'bytes 0-{SIZE-1}/18450132997' or len(resp.content) != SIZE:
        raise ValueError('Invalid original RSL prefix')
    data = zlib.decompressobj(31).decompress(resp.content)
    rows = []
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        while True:
            try:
                member = archive.next()
            except tarfile.ReadError:
                break
            if member is None:
                break
            match = re.fullmatch(r'RSL_(100|150)_(\d+)_([FM]\d{3})_(\d+)\.wav',Path(member.name).name,re.I)
            if not match or match[3].upper() == 'F001' or member.offset_data+member.size > len(data):
                continue
            body = archive.extractfile(member).read()
            audio,rate = sf.read(io.BytesIO(body),always_2d=True,dtype='float32')
            rows.append(dict(member=member.name,sha256=hashlib.sha256(body).hexdigest(),
                        distance=int(match[1])/100,azimuth=int(match[2]),speaker=match[3],
                        split='check' if hashlib.sha256(member.name.encode()).digest()[0]%2 else 'calibrate',
                        lag_samples=measure(audio,rate).tolist()))
    possibilities = []
    for order in itertools.permutations(range(4)):
        errors = {k:[] for k in ['calibrate','check']}
        for row in rows:
            pred = expected(xyz[list(order)],row['azimuth'],row['distance'])
            errors[row['split']].extend(abs(pred-row['lag_samples']))
        possibilities.append(dict(order=list(order),**{k:float(np.median(v)) for k,v in errors.items()}))
    train = sorted(possibilities,key=lambda r:r['calibrate'])
    check = sorted(possibilities,key=lambda r:r['check'])
    selected = train[0]
    ok = (selected == check[0] and selected['check'] <= 1.5 and check[1]['check']-selected['check'] >= .25)
    out = dict(protocol_sha256=digest(ROOT/'protocol.json'),partial_archive_sha256=hashlib.sha256(resp.content).hexdigest(),
               board_sha256=board_sha,nominal_label_order=[0,1,2,3],labels_by_wav=[i+1 for i in selected['order']],
               selected=selected,ordering_accepted=ok,ranked_by_calibration=train,ranked_by_check=check,
               counts={split:sum(x['split']==split for x in rows) for split in ['calibrate','check']},measurements=rows)
    (ROOT/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:out[k] for k in ['counts','labels_by_wav','selected','ordering_accepted']},indent=2))


if __name__ == '__main__':
    main()
