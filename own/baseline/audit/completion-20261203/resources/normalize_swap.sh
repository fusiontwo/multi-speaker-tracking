#!/bin/bash
set -eu
# Host swap is informational under the current resource policy.
exec swapon --show --bytes
