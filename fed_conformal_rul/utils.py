"""Utility helpers for CUDA verification, deterministic seeding, and logging."""

from __future__ import annotations

import os
import random
import sys
import numpy as np
import torch


def verify_cuda_or_die() -> torch.device:
    """Strictly verify CUDA availability and log GPU details. Never fall back to CPU."""
    if not torch.cuda.is_available():
        msg = (
            "\n[FATAL] CUDA is NOT available in this Python environment!\n"
            f"  Python executable : {sys.executable}\n"
            f"  PyTorch version   : {torch.__version__}\n"
            f"  torch.version.cuda: {torch.version.cuda}\n"
            "Do NOT run on CPU. Install a CUDA-enabled PyTorch wheel, e.g.:\n"
            "  pip install torch --index-url https://download.pytorch.org/whl/cu128\n"
        )
        print(msg, file=sys.stderr, flush=True)
        raise RuntimeError("CUDA is unavailable; aborting strictly as requested.")

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024 ** 3)
    print("=" * 70, flush=True)
    print("[CUDA VERIFIED]", flush=True)
    print(f"  Python     : {sys.executable}", flush=True)
    print(f"  PyTorch    : {torch.__version__}", flush=True)
    print(f"  CUDA ver   : {torch.version.cuda}", flush=True)
    print(f"  GPU        : {props.name}", flush=True)
    print(f"  VRAM       : {vram_gb:.2f} GB ({props.total_memory // (1024 ** 2)} MiB)", flush=True)
    print(f"  cuDNN      : {torch.backends.cudnn.version()}", flush=True)
    print("=" * 70, flush=True)
    return device


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
