#!/usr/bin/env python3
# The shebang above selects Python 3 from PATH for direct execution.

# Import the entry point that parses arguments and dispatches CLI commands.
from uma_recorder.cli import main

# Start the CLI only when this file is executed directly.
if __name__ == '__main__':
    # Run the command and exit with the status code returned by main().
    raise SystemExit(main())
