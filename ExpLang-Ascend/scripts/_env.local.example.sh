#!/bin/bash
# Per-machine overrides, copied to scripts/_env.local.sh (git-ignored).
# Every value below is optional; _env.sh has portable defaults.
#
#   cp scripts/_env.local.example.sh scripts/_env.local.sh
#   ${EDITOR:-vi} scripts/_env.local.sh

# Root that holds data/ models/ checkpoints/ pylibs/ (default: parent of this checkout)
# export EXP=/path/to/exp

# Python environment with torch_npu / vLLM / verl (default: $EXP/venv)
# export V=/path/to/venv

# NPU ids. DEVS_TRAIN is comma separated (GRPO training); DEVS_GEN is a space
# separated pool from which each evaluation driver takes the i-th id with `dev i`.
# export DEVS_TRAIN=0,1,2,3,4,5,6,7
# export DEVS_GEN="0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15"

# Results / logs (default: this checkout, out/ and logs/ are git-ignored)
# export WORK=/path/to/work
