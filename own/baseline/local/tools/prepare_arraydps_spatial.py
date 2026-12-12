"""Run MERL's own generator for a contiguous set of original test IDs in private scratch space."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import zipfile

import numpy as np
from urllib.request import urlopen
from scipy.io import loadmat
import soundfile as sf

BASE = Path(__file__).resolve().parents[1]
ROOT = (BASE / '.artifacts').resolve()
SPATIAL_SHA = '808209bc77e2c9b4a1f5fdcaa37d78ea59f4c54f046ce51270df8c8bb9f42604'
RIR_REV = '5eb70f066b74ff18c2be61c97e8e666f8492c149'


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def octave_env():
    usr = ROOT / 'env/arraydps-merl-octave/usr'
    libs = [usr / 'lib', usr / 'lib/x86_64-linux-gnu/octave/8.4.0', usr / 'lib/x86_64-linux-gnu']
    env = dict(os.environ, OCTAVE_HOME=str(usr), OCTAVE_EXEC_HOME=str(usr), LD_LIBRARY_PATH=':'.join(map(str, libs)),
               OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', OCTAVE_HISTFILE='/dev/null')
    paths = [usr / 'share/octave/packages/signal-1.4.5']
    paths.extend((usr / 'lib/x86_64-linux-gnu/octave/packages/signal-1.4.5').glob('*'))
    return usr, env, paths


def identity(fields):
    return tuple((Path(name).stem, float(gain)) for name, gain in zip(fields[::2], fields[1::2]))


def matlab_path(path):
    return "'" + str(path).replace("'", "''") + "'"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--speakers', type=int, choices=(2, 3), required=True)
    parser.add_argument('--start', type=int, required=True, help='Zero-based MERL spatial test list index')
    parser.add_argument('--count', type=int, default=1)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--octave-filter', action='store_true', help='Diagnostic using the Octave package default resampling filter.')
    parser.add_argument('--legacy-octave-wavwrite', action='store_true', help='Compare Octave float input serialization for the historical three-speaker script.')
    args = parser.parse_args()
    assert 0 <= args.start < args.start + args.count <= 3000
    args.output.mkdir(parents=True, exist_ok=False)
    spatial = ROOT / 'docs/merl-spatialize_wsj0-mix.zip'
    if not spatial.exists():
        with urlopen('https://www.merl.com/research/highlights/deep-clustering/spatialize_wsj0-mix.zip', timeout=180) as response:
            content = response.read()
        assert hashlib.sha256(content).hexdigest() == SPATIAL_SHA
        spatial.write_bytes(content)
    assert digest(spatial) == SPATIAL_SHA
    sources = ROOT / 'src/arraydps-rir-generator'
    if not sources.exists():
        subprocess.run(['git', 'clone', 'https://github.com/ehabets/RIR-Generator.git', sources], check=True)
        subprocess.run(['git', '-C', sources, 'checkout', '--detach', RIR_REV], check=True)
    assert subprocess.check_output(['git', '-C', sources, 'rev-parse', 'HEAD'], text=True).strip() == RIR_REV
    archive = ROOT / 'docs/merl-create-speaker-mixtures.zip'
    assert digest(archive) == '6833b01fe2f7b7c63c2e197c56eeb07686b7386e9796543789ad60b4fd34eb63'
    speakers = args.speakers
    with tempfile.TemporaryDirectory(dir=os.environ['XDG_RUNTIME_DIR'], prefix='merl-spatial-') as tmp:
        work = Path(tmp)
        with zipfile.ZipFile(spatial) as release:
            for name in release.namelist():
                if name.endswith(('.flist', '.m')) or name == 'rir_info.mat':
                    (work / name).write_bytes(release.read(name))
        # Octave importdata guesses delimiters inside the WSJ IDs. MERL's .flist is one exact filename per line.
        sm = work / 'spatialize_wsj0_mix.m'
        source = sm.read_text()
        line = "flist = importdata(['wsj0-',num2str(num_speakers),'mix_',dataset,'.flist']);"
        assert source.count(line) == 1
        loader = "fid=fopen(['wsj0-',num2str(num_speakers),'mix_',dataset,'.flist'],'r'); flist=textscan(fid,'%s'); fclose(fid); flist=flist{1};"
        sm.write_text(source.replace(line, loader))
        flist = (work / f'wsj0-{speakers}mix_tt.flist').read_text().splitlines()
        chosen = flist[args.start:args.start + args.count]
        with zipfile.ZipFile(archive) as release:
            for name in ('activlev.m', 'maxfilt.m'):
                (work / name).write_bytes(release.read(name))
            source_lines = release.read(f'mix_{speakers}_spk_tt.txt').decode().splitlines()
            script = release.read(f'create_wav_{speakers}speakers.m').decode()
        mapping = {identity(line.split()): line for line in source_lines}
        keys = [identity(Path(name).stem.split('_')) for name in chosen]
        assert len(flist) == len(mapping) == 3000
        (work / f'mix_{speakers}_spk_tt.txt').write_text('\n'.join(mapping[key] for key in keys) + '\n')
        origin = ROOT / 'data/arraydps'
        script = re.sub(r'^data_type\s*=.*', "data_type = {'tt'};", script, flags=re.M)
        script = re.sub(r'^wsj0root\s*=.*', 'wsj0root = ' + matlab_path(str(origin) + '/') + ';', script, flags=re.M)
        for rate in (8, 16):
            script = re.sub(rf'^output_dir{rate}k\s*=.*', f"output_dir{rate}k='./wsj0-mix/{speakers}speakers/wav{rate}k';", script, flags=re.M)
        script = re.sub(r'^min_max\s*=.*', "min_max = {'min'};", script, flags=re.M)
        if not args.octave_filter:
            # MATLAB Signal Processing Toolbox resample default n=10, beta=5.
            # These WSJ originals are exclusively 16 kHz and the evaluation uses 8 kHz.
            script = re.sub(r'resample\((s[123]),fs8k,fs\)', r'resample(\1,1,2,merl_resample_filter)', script)
            filt = "assert(fs == 16000 && fs8k == 8000);\nmerl_resample_filter = firls(40,[0 .5 .5 1],[1 1 0 0]); merl_resample_filter = merl_resample_filter(:).*kaiser(41,5); merl_resample_filter = merl_resample_filter/sum(merl_resample_filter);\n"
            script = script.replace('s1_8k=resample', filt + 's1_8k=resample')
        if speakers == 3:
            script = script.replace("addpath('./voicebox')", '').replace('wavread(', 'audioread(')
            quantize = "audiowrite(name,y,fs,'BitsPerSample',16)" if args.legacy_octave_wavwrite else "audiowrite(name,int16(round(y*32768)),fs)"
            (work / 'wavwrite.m').write_text(f"function wavwrite(y,fs,name)\n{quantize};\nend\n")
        (work / 'create_test.m').write_text(script)
        usr, env, paths = octave_env()
        rir_dir = work / 'RIR-Generator-master'
        rir_dir.mkdir()
        # Octave implements MATLAB's matrix API in its public mex.h.
        (rir_dir / 'matrix.h').write_text('#include <mex.h>\n')
        subprocess.run([usr / 'bin/mkoctfile', '--mex', '-I' + str(rir_dir), sources / 'rir_generator.cpp', '-o', rir_dir / 'rir_generator.mex'], env=env, cwd=work, check=True)
        run_octave = [usr / 'bin/octave-cli', '-q', '--no-init-file', '--eval']
        add_paths = "save_default_options('-mat7-binary');" + ''.join(f'addpath({matlab_path(p)});' for p in paths)
        subprocess.run(run_octave + [add_paths + 'create_test;'], env=env, cwd=work, check=True)
        spatial_cmd = f"spatialize_wsj0_mix({speakers},'min',8000,{25001+args.start},{25000+args.start+args.count},0,1);"
        subprocess.run(run_octave + [add_paths + spatial_cmd], env=env, cwd=work, check=True)
        records = []
        for i, name in enumerate(chosen, args.start):
            frame_root = work / f'wsj0-mix/{speakers}speakers_reverb/wav8k/min/tt'
            paths = [frame_root / t / name for t in ['mix'] + [f's{n}' for n in range(1, speakers + 1)]]
            files = {}
            for src in paths:
                info = sf.info(src)
                assert (info.samplerate, info.channels, info.subtype) == (8000, 8, 'PCM_16')
                target = args.output / f'{i:04d}' / (src.parent.name + '.wav')
                target.parent.mkdir(exist_ok=True)
                shutil.copyfile(src, target)
                files[src.parent.name] = dict(file=str(target.relative_to(args.output)), sha256=digest(src), frames=info.frames)
            record = dict(index=i, id=name, rir_index=i+25001, files=files,
                          original_sha256={p: digest(origin / p) for p in mapping[keys[i-args.start]].split()[::2]})
            if i == 999 and speakers == 2:
                with zipfile.ZipFile(spatial) as z:
                    gold = loadmat(io.BytesIO(z.read('rir_26000.mat')))
                    pcm, rate = sf.read(io.BytesIO(z.read(name)), dtype='int16')
                actual = loadmat(work / 'wsj0-mix/RIRs_8k/rir_26000.mat')
                rir_errors = {k: float(np.max(np.abs(gold[k] - actual[k]))) for k in gold if k.startswith('h_')}
                produced, rate2 = sf.read(paths[0], dtype='int16')
                assert pcm.shape == produced.shape and rate == rate2 == 8000
                diff = pcm.astype(np.int32) - produced
                record['merl_control'] = dict(rir_max_abs=rir_errors, pcm_shape=list(pcm.shape), pcm_max_abs=int(np.max(np.abs(diff))),
                                              pcm_rmse=float(np.mean(diff.astype(float)**2)**0.5), changed=int(np.count_nonzero(diff)))
            records.append(record)
        (args.output / 'manifest.json').write_text(json.dumps(dict(speakers=speakers, filter='Octave native' if args.octave_filter else 'MATLAB documented Kaiser',
                    spatial_zip_sha256=SPATIAL_SHA, rir_commit=RIR_REV, records=records), indent=2) + '\n')


if __name__ == '__main__':
    main()
