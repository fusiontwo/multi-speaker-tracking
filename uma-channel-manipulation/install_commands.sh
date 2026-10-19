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
            echo "Cannot install over an existing file: $recorder_link" >&2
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
echo "Installed: $recorder_bin/{umadevices,umastart,umastatus,umastop,umaplay}"
case ":$PATH:" in
    *":$recorder_bin:"*) echo 'Commands are available from any directory. Run hash -r if needed.' ;;
    *) echo 'Run in this terminal: export PATH="$HOME/.local/bin:$PATH"'
       echo 'Add the same line to ~/.profile to keep it after login.' ;;
esac
