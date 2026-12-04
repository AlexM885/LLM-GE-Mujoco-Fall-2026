#!/bin/bash
# Forward existing submission commands to the grouped script.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$SCRIPT_DIR/scripts/islands/submit_AgenticIslands.sh" "$@"
