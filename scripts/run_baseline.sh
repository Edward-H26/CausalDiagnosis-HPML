#!/usr/bin/env bash
# Times the diagnosis server of the baseline commit on episodes that need no model. The script itself is CausalDiagnosis/scripts/run_baseline.sh.
set -euo pipefail
exec bash "$(dirname "$0")/../CausalDiagnosis/scripts/run_baseline.sh" "$@"
