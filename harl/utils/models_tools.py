"""Model and device utilities."""
import torch
import torch.nn as nn


def get_free_gpu() -> int:
    """Return the CUDA device index with the highest free memory ratio."""
    best_id = 0
    best_ratio = -1.0
    for i in range(torch.cuda.device_count()):
        free_mem, total_mem = torch.cuda.mem_get_info(i)
        ratio = free_mem / total_mem
        if ratio > best_ratio:
            best_ratio = ratio
            best_id = i
    return best_id


def init_device(device_cfg: dict) -> torch.device:
    """Initialize torch device and thread settings."""
    torch_threads = device_cfg.get("torch_threads")
    if torch_threads is not None and torch_threads > 0:
        torch.set_num_threads(int(torch_threads))

    if device_cfg.get("cuda", True) and torch.cuda.is_available():
        gpu_id = device_cfg.get("gpu_id")
        if gpu_id is not None:
            device = torch.device(f"cuda:{gpu_id}")
        elif torch.cuda.device_count() > 1:
            device = torch.device(f"cuda:{get_free_gpu()}")
        else:
            device = torch.device("cuda:0")

        if device_cfg.get("cuda_deterministic", False):
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
        print(f"Using device: {device}")
        return device

    device = torch.device("cpu")
    print("Using device: cpu")
    return device


def get_active_func(activation_func: str) -> nn.Module:
    """Return activation module by name."""
    activations = {
        "sigmoid": nn.Sigmoid,
        "tanh": nn.Tanh,
        "relu": nn.ReLU,
        "leaky_relu": nn.LeakyReLU,
        "selu": nn.SELU,
        "hardswish": nn.Hardswish,
        "mish": nn.Mish,
        "identity": nn.Identity,
    }
    if activation_func not in activations:
        raise ValueError(f"Unsupported activation function: {activation_func}")
    return activations[activation_func]()


def update_linear_schedule(optimizer, step: int, total_steps: int, initial_lr: float) -> None:
    """Linearly decay learning rate."""
    lr = initial_lr * max(0.0, 1.0 - (step - 1) / float(max(total_steps, 1)))
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
