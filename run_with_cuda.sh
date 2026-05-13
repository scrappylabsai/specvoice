#!/usr/bin/env bash
# Shim: prepend CUDA 12 .so paths so CTranslate2 finds libcublas.so.12 / libcudnn.so.9
# on a CUDA-13 host.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"

PATHS="$(.venv/bin/python -c '
import os, glob
roots = []
for pkg in ("nvidia.cublas", "nvidia.cudnn"):
    try:
        mod = __import__(pkg, fromlist=[""])
        # Namespace packages have __path__ but no __file__
        for p in getattr(mod, "__path__", []):
            lib = os.path.join(p, "lib")
            if os.path.isdir(lib):
                roots.append(lib)
    except Exception:
        pass
print(":".join(roots))
')"

export LD_LIBRARY_PATH="$PATHS:$LD_LIBRARY_PATH"
exec .venv/bin/python "$@"
