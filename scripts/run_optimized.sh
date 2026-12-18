#!/usr/bin/env bash
# Times the optimized CausalDiagnosis MCP and compares its answers with the baseline byte by byte. The script itself is CausalDiagnosis/scripts/run_optimized.sh.
set -euo pipefail
exec bash "$(dirname "$0")/../CausalDiagnosis/scripts/run_optimized.sh" "$@"
