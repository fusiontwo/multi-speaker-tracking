#!/usr/bin/env bash
set -euo pipefail
recorder_dir=$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")
recorder_bin="$HOME/.local/bin"
mkdir -p -- "$recorder_bin"
recorder_commands=(umadevices umastart umastatus umastop umaplay)
# Check every destination before installing any command.
for recorder_command in "${recorder_commands[@]}"; do
    recorder_link="$recorder_bin/$recorder_command"
    if [[ -e "$recorder_link" || -L "$recorder_link" ]]; then
        if [[ ! -L "$recorder_link" ]] || [[ "$(readlink -f -- "$recorder_link")" != "$recorder_dir/$recorder_command" ]]; then
            echo "다른 파일이 있어 설치하지 않았습니다: $recorder_link" >&2
            exit 1
        fi
    fi
done
for recorder_command in "${recorder_commands[@]}"; do
    chmod +x -- "$recorder_dir/$recorder_command"
    recorder_link="$recorder_bin/$recorder_command"
    if [[ ! -L "$recorder_link" ]]; then
        ln -s -- "$recorder_dir/$recorder_command" "$recorder_link"
    fi
done
echo "설치 완료: $recorder_bin/{umadevices,umastart,umastatus,umastop,umaplay}"
case ":$PATH:" in
    *":$recorder_bin:"*) echo '어느 폴더에서든 사용할 수 있습니다. 기존 터미널에서는 필요하면 hash -r을 실행하세요.' ;;
    *) echo '현재 터미널에서 실행하세요: export PATH="$HOME/.local/bin:$PATH"'
       echo '다음 로그인에도 적용하려면 같은 줄을 ~/.profile에 추가하세요.' ;;
esac
