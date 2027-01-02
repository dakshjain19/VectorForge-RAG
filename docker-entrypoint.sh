#!/bin/sh
set -eu

# Existing named volumes may be root-owned from older image versions. Fix
# the mount-point ownership before dropping privileges; data files themselves
# remain readable and can be atomically replaced through directory access.
chown 10001:10001 /app/data
exec setpriv --reuid=10001 --regid=10001 --clear-groups "$@"
