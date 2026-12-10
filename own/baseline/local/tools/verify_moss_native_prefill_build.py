"""Verify the exact FlashInfer prefill that failed during the first Movie request."""
import argparse
import json
import shutil
from pathlib import Path
import subprocess

from moss_serving_runtime import artifacts, base, cutlass_lock, digest, ninja_lock, verify_ninja


def main(runtime):
    failure=artifacts/'outputs/moss-native-serving-prefix-cutlass'
    command=json.loads((failure/'command.json').read_bytes())
    response=json.loads((failure/'response.json').read_bytes())
    trace=(failure/'server.log').read_text()
    assert command['cutlass_lock_sha256']==digest(cutlass_lock) and response['detail']=="[Errno 2] No such file or directory: 'ninja'"
    assert 'flashinfer/prefill.py' in trace and 'get_batch_prefill_module(' in trace and 'run_ninja(' in trace
    ninja=verify_ninja(runtime)
    cache=Path.home()/'.cache/sglang/.cache/flashinfer/0.7.1/120f'
    kernel='batch_prefill_with_kv_cache_dtype_q_bf16_dtype_kv_bf16_dtype_o_bf16_dtype_idx_i32_head_dim_qk_128_head_dim_vo_128_posenc_0_use_swa_False_use_logits_cap_False_f16qk_False_kv_stride_equal'
    build=cache/'cached_ops'/kernel
    binary=build/(kernel+'.so')
    listing=sorted((cache/'generated'/kernel).glob('*'))
    assert binary.read_bytes()[:4]==b'\x7fELF' and listing and all(p.is_file() for p in listing)
    status=subprocess.check_output([ninja,'-n','-C',build,'-f',build/'build.ninja'],text=True)
    assert 'no work to do' in status
    logfile=artifacts/'logs/moss-serving-prefill-native-build.log'
    assert str(binary) in logfile.read_text()
    saved=artifacts/'outputs/moss-native-serving-prefill-build'
    saved.mkdir(exist_ok=True)
    for path in [build/'build.ninja',binary,*listing]:
        target=saved/path.name
        if not target.exists():
            partial=target.with_suffix(target.suffix+'.pending')
            shutil.copyfile(path,partial)
            partial.replace(target)
        assert digest(target)==digest(path)
    info=dict(preserved=str(saved),failed_command_sha256=digest(failure/'command.json'),failed_log_sha256=digest(failure/'server.log'),
              http_error=response,previous_packages_sha256=digest(failure/'packages.json'),ninja_lock_sha256=digest(ninja_lock),
              kernel=kernel,source_files_sha256={p.name:digest(p) for p in listing},build_file_sha256=digest(build/'build.ninja'),
              cuda_compiler=subprocess.check_output(['/usr/local/cuda/bin/nvcc','--version'],text=True).strip(),
              objects={p.name:digest(p) for p in sorted(build.glob('*.o'))},binary_sha256=digest(binary),build_log_sha256=digest(logfile),
              scope='Compiled the SM120f BF16 prefill requested by the native server. Execution of a complete model request is a separate check.')
    output=base/'evidence/inputs/moss-native-serving-prefill-build.json'
    output.write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    print(len(info['objects']),binary.stat().st_size,info['binary_sha256'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runtime',type=Path)
    main(parser.parse_args().runtime.resolve())
