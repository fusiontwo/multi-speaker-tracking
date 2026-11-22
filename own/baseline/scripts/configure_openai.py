"""Interactive local key entry. Never accepts secrets as command-line arguments."""
import getpass
import os
from pathlib import Path
import sys

KEY_PATH = Path.home()/'.config/multi-speaker/openai_api_key'


def main():
    if not sys.stdin.isatty():
        raise RuntimeError('Run this command in your own interactive terminal')
    if KEY_PATH.exists():
        raise FileExistsError('A key is already configured; its contents are never displayed')
    value = getpass.getpass('Paste OpenAI API key (input hidden): ').strip()
    if len(value) < 20 or any(c.isspace() for c in value) or not value.isascii():
        raise ValueError('Expected one nonempty API key; nothing was saved')
    KEY_PATH.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    descriptor = os.open(KEY_PATH, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, 'w') as stream:
        stream.write(value+'\n')
    print('Saved private API credential at '+str(KEY_PATH)+' (mode 0600).')
    print('The key was not printed or added to the project.')


if __name__ == '__main__':
    main()
