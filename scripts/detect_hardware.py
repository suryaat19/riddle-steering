#!/usr/bin/env python
"""Report the accelerator and which hardware profile under configs/kaggle/ fits it.

    python scripts/detect_hardware.py            # human readable
    python scripts/detect_hardware.py --profile  # just the profile path, for scripts

Run it as its own process: on TPU, only one process may hold the chips at a time, so a
notebook kernel that probed the device itself would block every later stage.
"""
from __future__ import annotations

import argparse
import sys

from riddle_steering import device as dev

PROFILES = {"tpu": "configs/kaggle/tpu_v5e8.yaml",
            "gpu2": "configs/kaggle/gpu_t4x2.yaml",
            "gpu1": "configs/kaggle/gpu_p100.yaml"}


def detect() -> tuple[str, str | None, str]:
    """(backend, profile path or None, description)."""
    import torch

    if torch.cuda.is_available():
        try:
            torch.zeros(8, device="cuda").sum().item()
        except RuntimeError as exc:   # e.g. "no kernel image is available" on Pascal
            raise SystemExit(
                f"CUDA is visible but cannot run a kernel: {exc}\n"
                "On a P100 this means the installed torch has no sm_60 kernels. Reinstall "
                'one that does:  pip install "torch<2.8" --index-url '
                "https://download.pytorch.org/whl/cu126") from exc
        names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        total = sum(torch.cuda.get_device_properties(i).total_memory
                    for i in range(len(names))) / 1e9
        key = "gpu2" if len(names) >= 2 else "gpu1"
        return "cuda", PROFILES[key], f"{len(names)} x {names[0]} ({total:.0f} GB total)"
    if dev.tpu_visible():
        return "tpu", PROFILES["tpu"], "TPU (torch_xla present, TPU device nodes visible)"
    return "cpu", None, "no GPU or TPU visible"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", action="store_true", help="print only the profile path")
    args = parser.parse_args()
    backend, profile, description = detect()
    if args.profile:
        if profile is None:
            print("no accelerator found", file=sys.stderr)
            return 1
        print(profile)
        return 0
    print(f"backend : {backend}\nhardware: {description}\nprofile : {profile or '-'}")
    if profile is None:
        print("\nTurn on an accelerator: Notebook settings > Accelerator "
              "(GPU T4 x2, GPU P100 or TPU v5e-8).")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
