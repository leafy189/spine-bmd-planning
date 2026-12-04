"""Quick environment & GPU sanity check for spine-bmd-planning."""

import importlib
import sys


def main() -> None:
    print(f"Python: {sys.version.split()[0]}")

    try:
        import torch

        print(f"PyTorch: {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            print(f"VRAM: {vram_gb:.2f} GB")
    except Exception as exc:
        print(f"[ERROR] PyTorch check failed: {exc}")

    packages = [
        "SimpleITK",
        "nibabel",
        "numpy",
        "scipy",
        "skimage",
        "pandas",
        "matplotlib",
        "pyvista",
        "totalsegmentator",
    ]
    for pkg in packages:
        try:
            mod = importlib.import_module(pkg)
            ver = getattr(mod, "__version__", "installed")
            print(f"[OK] {pkg}: {ver}")
        except Exception as exc:
            print(f"[MISSING] {pkg}: {exc}")


if __name__ == "__main__":
    main()
