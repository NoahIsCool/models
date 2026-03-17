#!/usr/bin/env bash
TORCH_LIB="$(dirname "$0")/.venv/lib/python3.11/site-packages/torch/lib"
if [[ "$(uname)" == "Darwin" ]]; then
    echo Darwin
    export DYLD_LIBRARY_PATH="$TORCH_LIB:$DYLD_LIBRARY_PATH"
else
    export LD_LIBRARY_PATH="$TORCH_LIB:$LD_LIBRARY_PATH"
    export LD_PRELOAD="$TORCH_LIB/libtorch_cuda.so"
fi
exec "$(dirname "$0")/target/release/hmm" "$@"
