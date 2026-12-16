#!/usr/bin/env bash
# Fetches UCI dataset 447 and builds the data file of the hydraulic rig. The script itself is CausalDiagnosis/scripts/download_dataset.sh.
set -euo pipefail
exec bash "$(dirname "$0")/../CausalDiagnosis/scripts/download_dataset.sh" "$@"
