# Source me:  source tchenv.fish
# Sets libtorch environment variables needed by any tch-rs binary in this project.

set -l _tchenv_dir (cd (status dirname); and pwd)
set -gx TORCH_LIB "$_tchenv_dir/.venv/lib/python3.12/site-packages/torch/lib"

if set -q LD_LIBRARY_PATH
    set -gx LD_LIBRARY_PATH "$TORCH_LIB:$LD_LIBRARY_PATH"
else
    set -gx LD_LIBRARY_PATH "$TORCH_LIB"
end

set -gx LD_PRELOAD "$TORCH_LIB/libtorch_cuda.so"