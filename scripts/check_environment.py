"""Report runtime readiness; exits nonzero if GPU, AIHWKIT, or weights are absent."""
import importlib.metadata as md
import json
from pathlib import Path
import socket
import sys

import torch
from huggingface_hub import snapshot_download

report = {"python": sys.version, "executable": sys.executable,
          "cuda_available": torch.cuda.is_available(), "torch_cuda": torch.version.cuda}
for name in ("torch", "transformers", "aihwkit-lightning"):
    try:
        report[name] = md.version(name)
    except md.PackageNotFoundError:
        report[name] = None
for host in ("github.com", "huggingface.co"):
    try:
        socket.getaddrinfo(host, 443)
        report[host] = "DNS OK"
    except OSError as exc:
        report[host] = str(exc)
try:
    location = snapshot_download("HuggingFaceTB/SmolLM2-135M-Instruct", local_files_only=True)
    report["model_snapshot"] = location
    files = list(Path(location).glob("*.safetensors"))
    report["weights_cached"] = bool(files) and all(p.exists() for p in files)
except Exception as exc:
    report["model_snapshot"] = str(exc)
    report["weights_cached"] = False
report["ready"] = bool(report["cuda_available"] and report["aihwkit-lightning"] and report["weights_cached"])
Path("artifacts").mkdir(exist_ok=True)
Path("artifacts/environment-check.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
sys.exit(0 if report["ready"] else 1)
