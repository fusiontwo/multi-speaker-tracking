"""Build the original Cython/C++ RIR dependency from the preserved Marvin Ritter revision."""
from pathlib import Path
import shutil
import subprocess
import sys
from evaluation.io import digest
from scripts.serial_experiments import save


def main():
    repo=Path('vendor/jsalt_rir_generator')
    commit='a08df33971508d525fe706b94cce457c5fff747c'
    if not repo.exists():
        subprocess.run(['git','clone','https://github.com/ty274/rir-generator.git',str(repo)],check=True)
        subprocess.run(['git','-C',str(repo),'checkout','--detach',commit],check=True)
    if subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()!=commit:
        raise ValueError('Different implementation of the cited RIR generator')
    build=Path('.runtime/jsalt_rir_build');target=Path('.runtime/jsalt_nf')
    build.mkdir(parents=True,exist_ok=True);target.mkdir(parents=True,exist_ok=True)
    files=['Makefile','rirgen.cpp','rirgen.h','setup.py','cdefs.pxd','pyrirgen.pyx']
    for name in files:shutil.copyfile(repo/'python'/name,build/name)
    subprocess.run(['make','-C',str(build),'librirgen.so'],check=True)
    subprocess.run([sys.executable,'-m','pip','install','--no-deps','--no-build-isolation','--upgrade','--target',str(target),str(build.resolve()),'resampy==0.4.3'],check=True)
    shutil.copyfile(build/'librirgen.so',target/'librirgen.so')
    save(Path('results/logs/jsalt_nf_build.json'),dict(repository='https://github.com/ty274/rir-generator.git',
        original_commit=commit,sources={n:digest(repo/'python'/n) for n in files},library_sha256=digest(target/'librirgen.so'),
        module_sha256=digest(next(target.glob('pyrirgen*.so'))),compatibility='collections.abc.Iterable is exposed under its historical name only inside the native renderer subprocess.'))


if __name__=='__main__':
    main()
