"""
Part 3: Training-time optimization techniques, each isolated in a small
controlled experiment on the SAME model architecture, same synthetic
classification data, same batch size (128) and number of training steps
(50), varying only the technique under test.

Designed to run on CPU or Apple MPS locally (for correctness), and on a
CUDA GPU (e.g. Colab T4) for the authoritative CPU-vs-GPU / memory numbers,
matching the same run pattern as HW1's cuda.ipynb.
"""
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

SEED = 2096
BATCH_SIZE = 128
NUM_STEPS = 50
IN_DIM = 784
HIDDEN = 256
NUM_CLASSES = 10

torch.manual_seed(SEED)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_batch(device, batch_size=BATCH_SIZE, seed=None):
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    x = torch.randn(batch_size, IN_DIM, generator=g)
    y = torch.randint(0, NUM_CLASSES, (batch_size,), generator=g)
    return x.to(device), y.to(device)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def reset_peak_memory(device):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    elif device.type == "mps":
        torch.mps.empty_cache()


def peak_memory_mb(device):
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / 1e6
    if device.type == "mps":
        return torch.mps.current_allocated_memory() / 1e6
    return None


class MLP(nn.Module):
    def __init__(self, n_layers=3, hidden=HIDDEN, init_fn=None):
        super().__init__()
        dims = [IN_DIM] + [hidden] * n_layers + [NUM_CLASSES]
        self.layers = nn.ModuleList(
            [nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)]
        )
        # init_fn lets the weight-initialization experiment swap in a different starting
        # distribution (Xavier, Kaiming, all-zeros, ...) for every Linear layer's weights.
        if init_fn is not None:
            for layer in self.layers:
                init_fn(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x, use_checkpoint=False):
        for i, layer in enumerate(self.layers[:-1]):
            if use_checkpoint:
                # Activation checkpointing: don't keep this layer's output in memory for
                # backward; recompute it later instead. Trades extra compute for less memory.
                # `l=layer` freezes the loop variable for this lambda (Python closures capture
                # variables by reference, so without this every lambda would see the last layer).
                x = checkpoint(lambda inp, l=layer: F.relu(l(inp)), x, use_reentrant=False)
            else:
                x = F.relu(layer(x))
        return self.layers[-1](x)


def train_loop(model, device, num_steps=NUM_STEPS, use_checkpoint=False,
                grad_accum_steps=1, use_amp=False, seed=SEED):
    model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    # GradScaler multiplies the loss up before backward and back down before the optimizer
    # step, so small float16 gradients don't underflow to zero. Only matters for fp16 on CUDA.
    scaler = torch.amp.GradScaler(device.type, enabled=(use_amp and device.type == "cuda"))

    losses = []
    t0 = time.time()
    for step in range(num_steps):
        optimizer.zero_grad()
        step_loss = 0.0
        # Gradient accumulation: split one batch of BATCH_SIZE into `grad_accum_steps` smaller
        # micro-batches, backward() on each (gradients add up), then step the optimizer once.
        # This simulates training with the full batch size while only ever holding one
        # micro-batch of activations in memory at a time.
        micro_bs = BATCH_SIZE // grad_accum_steps
        for micro in range(grad_accum_steps):
            x, y = make_batch(device, batch_size=micro_bs, seed=seed * 1000 + step * 10 + micro)
            # Divide by grad_accum_steps so that summing the gradients from all micro-batches
            # (via repeated backward() calls, which PyTorch accumulates by default) gives the
            # same average gradient as one backward() on the full batch would.
            if use_amp:
                # Mixed precision: run the forward pass (and loss) in float16/bfloat16 instead
                # of float32. Faster and uses less memory on hardware with dedicated fp16
                # tensor cores (CUDA GPUs); autocast picks which ops are safe to downcast.
                with torch.autocast(device_type=device.type, dtype=torch.float16 if device.type == "cuda" else torch.bfloat16):
                    out = model(x, use_checkpoint=use_checkpoint)
                    loss = F.cross_entropy(out, y) / grad_accum_steps
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
            else:
                out = model(x, use_checkpoint=use_checkpoint)
                loss = F.cross_entropy(out, y) / grad_accum_steps
                loss.backward()
            step_loss += loss.item() * grad_accum_steps
        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        losses.append(step_loss / grad_accum_steps)
    sync(device)
    elapsed = time.time() - t0
    return {"elapsed_s": elapsed, "final_loss": losses[-1], "losses": losses}


def experiment_tensor_creation(device, n=200, shape=(1024, 1024)):
    print(f"\n--- 1. Tensor Creation: CPU vs {device} ---")
    t0 = time.time()
    for _ in range(n):
        _ = torch.randn(*shape)
    cpu_time = time.time() - t0

    t0 = time.time()
    for _ in range(n):
        _ = torch.randn(*shape, device=device)
    sync(device)
    device_time = time.time() - t0

    result = {"n_tensors": n, "shape": shape, "cpu_time_s": cpu_time, f"{device.type}_time_s": device_time}
    print(json.dumps(result, indent=2))
    return result


def experiment_weight_init(device):
    print(f"\n--- 2. Weight Initialization (device={device}) ---")
    inits = {
        "pytorch_default": None,
        "xavier_uniform": nn.init.xavier_uniform_,
        "kaiming_normal": lambda w: nn.init.kaiming_normal_(w, nonlinearity="relu"),
        "zeros": nn.init.zeros_,
    }
    results = {}
    for name, init_fn in inits.items():
        torch.manual_seed(SEED)
        model = MLP(init_fn=init_fn)
        r = train_loop(model, device, seed=SEED)
        results[name] = {"final_loss": r["final_loss"], "elapsed_s": r["elapsed_s"], "losses": r["losses"]}
        print(f"  {name}: final_loss={r['final_loss']:.4f} elapsed={r['elapsed_s']:.3f}s")
    return results


def experiment_activation_checkpointing(device):
    print(f"\n--- 3. Activation Checkpointing (device={device}) ---")
    results = {}
    for use_ckpt in [False, True]:
        torch.manual_seed(SEED)
        model = MLP(n_layers=6, hidden=512, init_fn=nn.init.kaiming_normal_)
        reset_peak_memory(device)
        r = train_loop(model, device, use_checkpoint=use_ckpt, seed=SEED)
        mem = peak_memory_mb(device)
        key = "with_checkpointing" if use_ckpt else "without_checkpointing"
        results[key] = {"final_loss": r["final_loss"], "elapsed_s": r["elapsed_s"], "peak_mem_mb": mem}
        print(f"  {key}: final_loss={r['final_loss']:.4f} elapsed={r['elapsed_s']:.3f}s peak_mem_mb={mem}")
    return results


def experiment_gradient_accumulation(device):
    print(f"\n--- 4. Gradient Accumulation (device={device}) ---")
    results = {}
    for accum in [1, 4]:
        torch.manual_seed(SEED)
        model = MLP(init_fn=nn.init.kaiming_normal_)
        reset_peak_memory(device)
        r = train_loop(model, device, grad_accum_steps=accum, seed=SEED)
        mem = peak_memory_mb(device)
        key = f"grad_accum_{accum}"
        results[key] = {"final_loss": r["final_loss"], "elapsed_s": r["elapsed_s"], "peak_mem_mb": mem}
        print(f"  {key}: final_loss={r['final_loss']:.4f} elapsed={r['elapsed_s']:.3f}s peak_mem_mb={mem}")
    return results


def experiment_mixed_precision(device):
    print(f"\n--- 5. Mixed Precision Training (device={device}) ---")
    results = {}
    for use_amp in [False, True]:
        torch.manual_seed(SEED)
        model = MLP(init_fn=nn.init.kaiming_normal_)
        reset_peak_memory(device)
        r = train_loop(model, device, use_amp=use_amp, seed=SEED)
        mem = peak_memory_mb(device)
        key = "amp" if use_amp else "fp32"
        results[key] = {"final_loss": r["final_loss"], "elapsed_s": r["elapsed_s"], "peak_mem_mb": mem}
        print(f"  {key}: final_loss={r['final_loss']:.4f} elapsed={r['elapsed_s']:.3f}s peak_mem_mb={mem}")
    return results


def main():
    device = get_device()
    print(f"Using device: {device}")
    if device.type != "cuda":
        print("NOTE: no CUDA GPU available in this environment -- memory-tracking "
              "APIs and mixed precision behave differently on CPU/MPS. Re-run this "
              "script on a CUDA runtime (e.g. Google Colab) for the authoritative "
              "GPU numbers referenced in the report.")

    all_results = {"device": str(device)}
    all_results["tensor_creation"] = experiment_tensor_creation(device)
    all_results["weight_init"] = experiment_weight_init(device)
    all_results["activation_checkpointing"] = experiment_activation_checkpointing(device)
    all_results["gradient_accumulation"] = experiment_gradient_accumulation(device)
    all_results["mixed_precision"] = experiment_mixed_precision(device)

    data_dir = Path(__file__).parent / "data"
    data_dir.mkdir(exist_ok=True)
    out_path = data_dir / f"part3_results_{device.type}.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
