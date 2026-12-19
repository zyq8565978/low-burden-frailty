"""Public software setup. Never import a cohort adapter or start an analysis here."""
import hashlib
from importlib.metadata import version
import os
from pathlib import Path
import socket
import subprocess
import sys
import venv


ROOT = Path(__file__).resolve().parent
ENV = ROOT / ".venv5070"
PY = ENV / "Scripts/python.exe"
WEIGHT = ROOT / "tabpfn-v2-classifier.ckpt"
SHA = "f65a35685aeef42e31b796d9bfa34e68d6fc780bc98e7bff7763802964cf435f"
GPU_TORCH = "2.7.1+cu128"
PACKAGES = {
    "numpy": "2.2.2", "pandas": "2.2.3", "scikit-learn": "1.6.1",
    "scipy": "1.15.1", "pyarrow": "18.1.0", "tabpfn": "2.0.9",
    "einops": "0.8.0", "huggingface-hub": "0.27.1",
    "catboost": "1.2.8", "lightgbm": "4.6.0", "xgboost": "3.1.2",
}


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def verify_file(path):
    need(path.is_file() and path.stat().st_size == 29016968, "Missing or wrong classifier size")
    with path.open("rb") as f:
        need(hashlib.file_digest(f, "sha256").hexdigest() == SHA, "Wrong classifier checksum")


def choose_weight():
    if not WEIGHT.exists():
        import tkinter as tk
        from tkinter import filedialog
        dialog = tk.Tk()
        dialog.withdraw()
        try:
            selected = filedialog.askopenfilename(
                parent=dialog, title="Select the original tabpfn-v2-classifier.ckpt",
                filetypes=[("TabPFN checkpoint", "*.ckpt")])
        finally:
            dialog.destroy()
        need(selected, "No download was attempted. Provide the original classifier and retry.")
        src = Path(selected)
        verify_file(src)
        raw = src.read_bytes()
        need(hashlib.sha256(raw).hexdigest() == SHA, "Classifier changed while reading")
        with WEIGHT.open("xb") as f:
            f.write(raw)
    need(WEIGHT.resolve() == WEIGHT, "Unexpected classifier redirect")
    verify_file(WEIGHT)


def platform_check():
    need(os.name == "nt" and sys.maxsize > 2**32 and sys.version_info[:2] == (3, 12),
         "Use 64-bit Windows and CPython 3.12")


def install():
    platform_check()
    need(sys.stdin.isatty() and sys.stdout.isatty(), "Interactive setup required")
    need(ENV.resolve() == ENV, "Install in a fresh local folder, not a junction")
    guard = ENV / "G18_5070_ENV.txt"
    if not ENV.exists():
        ENV.mkdir()
        guard.write_text("5070-public-1", encoding="ascii")
    need(guard.is_file() and guard.read_text("ascii") == "5070-public-1",
         "Unrecognised environment; use a fresh package folder")
    if not PY.exists():
        venv.EnvBuilder(with_pip=True).create(ENV)
    need(PY.resolve() == PY, "Unexpected Python redirect")
    cmd = [str(PY), "-I", "-B", "-X", "utf8"]
    pip = cmd + ["-m", "pip", "--isolated", "--disable-pip-version-check"]
    if not (ENV / "G18_READY").is_file():
        opts = pip + ["install", "--only-binary=:all:", "--no-input", "--no-cache-dir"]
        print("Installing CUDA PyTorch in the local environment...", flush=True)
        subprocess.run(opts + ["--index-url", "https://download.pytorch.org/whl/cu128",
                                "torch==" + GPU_TORCH], check=True)
        subprocess.run(opts + ["--index-url", "https://pypi.org/simple", "torch==" + GPU_TORCH] +
                       [k + "==" + v for k, v in PACKAGES.items()], check=True)
        subprocess.run(pip + ["check"], check=True)
    print("Public package installation complete. Checking the local classifier offline.", flush=True)
    choose_weight()
    subprocess.run(cmd + [str(Path(__file__).resolve()), "--check"], check=True)
    (ENV / "G18_READY").write_text("GPU_SMOKE_PASS", encoding="ascii")


def deny_network(*args, **kwargs):
    raise RuntimeError("This check must remain offline")


def verify_runtime():
    """Check software, local weights and GPU before any protected inputs are opened."""
    platform_check()
    need(Path(sys.prefix).resolve() == ENV, "Use this kit's .venv5070 interpreter")
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      TRANSFORMERS_OFFLINE="1", TABPFN_DISABLE_TELEMETRY="1",
                      DO_NOT_TRACK="1", TORCH_FORCE_WEIGHTS_ONLY_LOAD="1")
    socket.socket.connect = socket.socket.connect_ex = socket.create_connection = deny_network
    need(WEIGHT.resolve() == WEIGHT, "Unexpected classifier redirect")
    verify_file(WEIGHT)
    for name, pin in dict(PACKAGES, torch=GPU_TORCH).items():
        need(version(name) == pin, "Version mismatch: " + name)
    import torch
    need(torch.cuda.is_available() and torch.version.cuda == "12.8", "CUDA 12.8 not available")
    device = torch.cuda.get_device_name(0)
    need("RTX 5070" in device and torch.cuda.get_device_capability(0) == (12, 0),
         "This kit targets the new RTX 5070. No CPU fallback.")
    print(device, "torch", torch.__version__, "TabPFN", version("tabpfn"), flush=True)
    return WEIGHT


def smoke():
    path = verify_runtime()
    import numpy as np
    import torch
    from tabpfn import TabPFNClassifier
    a = torch.ones((128, 128), device="cuda")
    need((a @ a)[0, 0].item() == 128, "GPU arithmetic failed")
    # Artificial public software fixture, not a study sample or performance benchmark.
    x = np.random.default_rng(13).normal(size=(102, 58))
    model = TabPFNClassifier(model_path=path, device="cuda", n_estimators=1,
                             fit_mode="fit_preprocessors", n_jobs=1, random_state=13)
    model.fit(x[:96], np.arange(96) % 3)
    p = model.predict_proba(x[96:])
    torch.cuda.synchronize()
    need(p.shape == (6, 3) and np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
         and np.allclose(p.sum(axis=1), 1, rtol=0, atol=1e-5), "Classifier smoke test failed")
    print("GPU_SMOKE_PASS | Public software check only. No cohort records, no SHAP.")


if __name__ == "__main__":
    if sys.argv[1:] == ["--setup"]:
        install()
    elif sys.argv[1:] == ["--check"]:
        smoke()
    else:
        sys.exit("Use 01_SETUP.cmd on the new computer")
