"""Execute a local command with the private key in its environment, never argv."""
import os
import stat
import sys
from .configure_openai import KEY_PATH


def load_environment():
    environment = dict(os.environ)
    if environment.get('OPENAI_API_KEY'):
        return environment
    descriptor = os.open(KEY_PATH, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(descriptor) as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise PermissionError('Credential must be a private regular file owned by the current user')
        value = stream.read().strip()
    if not value or any(c.isspace() for c in value):
        raise ValueError('Invalid credential file; contents withheld')
    environment['OPENAI_API_KEY'] = value
    return environment


def main():
    command = sys.argv[1:]
    if command and command[0] == '--':
        command = command[1:]
    if not command:
        raise SystemExit('Usage: python -m scripts.with_openai_key -- COMMAND [ARGS]')
    os.execvpe(command[0], command, load_environment())


if __name__ == '__main__':
    main()
