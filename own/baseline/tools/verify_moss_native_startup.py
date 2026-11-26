"""Verify the native serving failure and re-import its exact failing GEMM dependency."""
import argparse
import json
from pathlib import Path
import subprocess

from moss_serving_runtime import artifacts,base,cutlass_files,cutlass_lock,digest,serving_environment


def read(p):
    return json.loads(p.read_bytes())


def verify(runtime):
    first=artifacts/'outputs/moss-native-serving-prefix-first'
    config=read(first/'command.json')
    before=(first/'server.log').read_text()
    assert 'ModuleNotFoundError: No module named \'cutlass\'' in before
    assert 'self.dual_gemm = DualGemm(' in before and 'from sglang.kernels.ops.gemm.cutedsl_dual_gemm import' in before
    assert not (first/'response.json').exists()
    assert digest(first/'packages.json')==config['packages_sha256']
    extra=cutlass_files(runtime)
    assert extra==read(cutlass_lock)
    command=['-c',"""import hashlib, importlib.metadata as md, inspect, json
from pathlib import Path
import cutlass, cutlass.cute
from sglang.kernels.ops.gemm.cutedsl_dual_gemm import MAX_DUAL_GEMM_DECODE_TOKENS, DualGemmQuantMode, can_use_dual_gemm
from sglang.srt.layers.dual_gemm import DualGemm
paths=[Path(cutlass.__file__),Path(cutlass.cute.__file__),Path(inspect.getfile(can_use_dual_gemm)),Path(inspect.getfile(DualGemm))]
print(json.dumps({'imports':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},'sglang':md.version('sglang'),'package_requires':[s for s in md.requires('sglang') if 'cutlass-dsl' in s]}))"""]
    with subprocess.Popen([runtime/'venv/bin/python',*command],env=serving_environment(runtime,True),
                          text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE) as child:
        stdout,stderr=child.communicate()
        if child.returncode:
            raise RuntimeError(stderr)
    actual=json.loads(stdout.strip().splitlines()[-1])
    assert extra['cutlass_sha256'] in actual['imports'].values() and extra['cute_sha256'] in actual['imports'].values()
    assert any('4.8.0' in r for r in actual['package_requires'])
    result=dict(source_revision=config['source_revision'],checkpoint_sha256=config['checkpoint_sha256'],
                original_command_sha256=digest(first/'command.json'),original_log_sha256=digest(first/'server.log'),
                original_received_response=False,root_exception="ModuleNotFoundError: No module named 'cutlass'",
                corrected_imports=actual,cutlass_lock_sha256=digest(cutlass_lock),
                scope='Exact imports from the failing model-layer constructor. A transcript requires the separate original-audio HTTP request.')
    second=artifacts/'outputs/moss-native-serving-prefix-cutlass'
    if (second/'completed.json').exists():
        config2=read(second/'command.json')
        for key in ('form','audio_sha256','checkpoint_sha256','hf_control_sha256','source_revision'):
            assert config2[key]==config[key]
        final=read(second/'completed.json')
        assert final['response_sha256']==digest(second/'response.json')
        result['corrected_native_request']=dict(command_sha256=digest(second/'command.json'),**final)
    (base/'evidence/inputs/moss-native-serving-startup.json').write_text(json.dumps(result,indent=2)+'\n')
    print(actual['sglang'],len(actual['imports']),'corrected_native_request' in result,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runtime',type=Path)
    verify(parser.parse_args().runtime.resolve())
