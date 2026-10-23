"""GPU identity helpers. Every result row produced by this repo is labelled
with the UUID returned by get_gpu_uuid() so measurements from different
Kaggle GPU configs never get mixed in analysis.
"""
import subprocess
import torch


def _nvidia_smi_query(fields, index=0):
    cmd = [
        "nvidia-smi",
        "--query-gpu=" + ",".join(fields),
        "--format=csv,noheader,nounits",
        "-i", str(index),
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True)
    row = out.stdout.strip().split("\n")[0]
    return [v.strip() for v in row.split(",")]


def get_gpu_uuid(index=0):
    return _nvidia_smi_query(["uuid"], index=index)[0]


def get_gpu_identity(index=0):
    fields = ["uuid", "name", "driver_version", "memory.total"]
    uuid, name, driver, mem_total_mib = _nvidia_smi_query(fields, index=index)
    return {
        "uuid": uuid,
        "name": name,
        "driver_version": driver,
        "vram_total_mib": float(mem_total_mib),
        "cuda_runtime_version": torch.version.cuda,
        "torch_version": torch.__version__,
    }


if __name__ == "__main__":
    import json
    n = torch.cuda.device_count()
    print("visible CUDA devices:", n)
    for i in range(n):
        print(json.dumps(get_gpu_identity(i)))
