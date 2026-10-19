#!/usr/bin/env python3
"""Build a user-local QasHCtl with channel labels matching physical IDs (1..N).

Tested on Ubuntu 24.04 with QasTools 1.4.0 / Qt 6.4.2. Build dependencies are
downloaded and extracted privately; no sudo or system package changes are used.
"""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parent
WORK = ROOT / '.uma16' / 'qashctl-numbering'
SOURCE_URL = ('https://archive.ubuntu.com/ubuntu/pool/universe/q/qastools/'
              'qastools_1.4.0.orig.tar.bz2')
SOURCE_SHA256 = '39f1cec8182738ff33fff89f874821ebcc5d3b6a76165f6319c88777e0f4a56a'
PACKAGES = ('cmake', 'cmake-data', 'libjsoncpp25', 'librhash0',
            'qt6-base-dev', 'qt6-base-dev-tools', 'qt6-svg-dev',
            'libasound2-dev', 'libudev-dev', 'qmake6', 'qmake6-bin',
            'libopengl-dev', 'libglx-dev', 'libgl-dev', 'libegl-dev',
            'libglvnd-dev', 'libxkbcommon-dev', 'libvulkan-dev')


def main():
    binary = Path.home() / '.local/lib/uma16/qashctl'
    link = Path.home() / '.local/bin/qashctl'
    desktop = Path.home() / '.local/share/applications/qashctl.desktop'
    marker = '# Managed by uma16 install_qashctl_numbering.py\n'
    if (link.exists() or link.is_symlink()) and (
            not link.is_symlink() or link.resolve() != binary.resolve()):
        raise RuntimeError(f'기존 실행 파일을 보존하기 위해 중단했습니다: {link}')
    if desktop.exists() and not desktop.read_text().startswith(marker):
        raise RuntimeError(f'기존 앱 바로가기를 보존하기 위해 중단했습니다: {desktop}')
    if binary.exists() and not (link.is_symlink() and desktop.exists()):
        raise RuntimeError(f'기존 파일을 보존하기 위해 중단했습니다: {binary}')
    for command in ('apt-get', 'dpkg-deb', 'patch', 'make', 'g++'):
        if not shutil.which(command):
            raise RuntimeError(f'빌드에 필요한 명령이 없습니다: {command}')

    packages = WORK / 'packages'
    deps = WORK / 'deps'
    packages.mkdir(parents=True, exist_ok=True)
    deps.mkdir(exist_ok=True)
    subprocess.run(['apt-get', 'download', *PACKAGES], cwd=packages, check=True)
    for package in packages.glob('*.deb'):
        subprocess.run(['dpkg-deb', '-x', str(package), str(deps)], check=True)
    # Qt's imported CMake targets expect the installed runtime libraries and
    # plugins beside their development files. Use links in this private prefix.
    for relative in ('lib/x86_64-linux-gnu', 'lib/x86_64-linux-gnu/qt6/plugins'):
        origin = Path('/usr') / relative
        target = deps / 'usr' / relative
        target.mkdir(parents=True, exist_ok=True)
        for item in origin.iterdir():
            if ((item.is_file() and '.so' in item.name)
                    or (relative.endswith('/plugins') and item.is_dir())):
                dest = target / item.name
                if not dest.exists() and not dest.is_symlink():
                    dest.symlink_to(item)

    archive = WORK / 'qastools_1.4.0.orig.tar.bz2'
    if not archive.exists():
        with urllib.request.urlopen(SOURCE_URL, timeout=30) as response:
            archive.write_bytes(response.read())
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise RuntimeError(f'원본 소스 SHA-256이 다릅니다: {archive}')
    with tarfile.open(archive) as source:
        source.extractall(WORK, filter='data')
    source = WORK / 'qastools-1.4.0'
    subprocess.run(['patch', '--batch', '-p1'], cwd=source, check=True,
                   input=(ROOT / 'qashctl-channels-1based.patch').read_bytes())
    prefix = deps / 'usr'
    libraries = prefix / 'lib/x86_64-linux-gnu'
    env = dict(os.environ, LD_LIBRARY_PATH=str(libraries))
    cmake = str(prefix / 'bin/cmake')
    build = WORK / 'build'
    subprocess.run([cmake, '-S', str(source), '-B', str(build),
                    '-DBUILD_LIST=qashctl', f'-DCMAKE_PREFIX_PATH={prefix}',
                    '-DCMAKE_INSTALL_PREFIX=/usr', '-DCMAKE_SKIP_RPATH=ON',
                    f'-DCMAKE_CXX_FLAGS=-I{prefix / "include"}',
                    f'-DCMAKE_EXE_LINKER_FLAGS=-L{libraries}',
                    '-DVERSION_SUFFIX=-channels1to16'], env=env, check=True)
    subprocess.run([cmake, '--build', str(build), '--parallel', '6'], env=env, check=True)
    # This binary uses the existing system runtime and qastools-common assets.
    built = build / 'qashctl/src/qashctl'
    # Upstream exits with -1 (shell status 255) after informational options.
    version = subprocess.run([str(built), '--version'], capture_output=True, text=True,
                             env=dict(os.environ, QT_QPA_PLATFORM='offscreen'))
    if version.returncode not in (0, 255) or '1.4.0-channels1to16' not in version.stdout:
        raise RuntimeError(f'실행 파일 확인 실패: {version.stdout}{version.stderr}')
    for parent in (binary.parent, link.parent, desktop.parent):
        parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=binary.parent, delete=False) as temp:
        temp.write(built.read_bytes())
        staged = Path(temp.name)
    staged.chmod(0o755)
    staged.replace(binary)
    if not link.is_symlink():
        link.symlink_to(binary)
    executable = str(link).replace('\\', '\\\\').replace('"', '\\"')
    executable = executable.replace('`', '\\`').replace('$', '\\$')
    desktop.write_text(marker + '[Desktop Entry]\nType=Application\n'
                       'Name=QasHCtl (channels 1-based)\n'
                       'Comment=Channel numbers match the microphone diagram and WAV files\n'
                       f'Exec="{executable}"\nIcon=qashctl\nTerminal=false\n'
                       'StartupNotify=false\nCategories=AudioVideo;Audio;Mixer;Qt;\n')
    print(f'설치 완료: {link}\nQasHCtl을 닫았다 다시 열면 채널이 1부터 표시됩니다.')


if __name__ == '__main__':
    main()
