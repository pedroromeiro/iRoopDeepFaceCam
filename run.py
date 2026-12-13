#!/usr/bin/env python3

import os
import sys

# Make NVIDIA CUDA/cuDNN DLLs shipped in the venv (nvidia-*-cu12 wheels) loadable
# so the onnxruntime CUDAExecutionProvider works without a system-wide CUDA install.
if sys.platform == 'win32':
    _nv_root = os.path.join(sys.prefix, 'Lib', 'site-packages', 'nvidia')
    if os.path.isdir(_nv_root):
        _bins = [os.path.join(_nv_root, _sub, 'bin') for _sub in sorted(os.listdir(_nv_root))]
        _bins = [_bin for _bin in _bins if os.path.isdir(_bin)]
        # Prepend to PATH so DLL dependencies resolve with any LoadLibrary flags
        os.environ['PATH'] = os.pathsep.join(_bins + [os.environ.get('PATH', '')])
        if hasattr(os, 'add_dll_directory'):
            for _bin in _bins:
                os.add_dll_directory(_bin)

from modules import core

if __name__ == '__main__':
    core.run()
