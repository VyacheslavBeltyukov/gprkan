"""Parameters, FLOPs and CPU inference latency."""
import time
import numpy as np
import torch


def flops(model, example):
    """FLOPs of one forward pass (matmul/conv via torch FlopCounterMode) + model.extra_flops() if any."""
    from torch.utils.flop_counter import FlopCounterMode
    model.eval().cpu()
    example = example.cpu()
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(example)
    extra = model.extra_flops(example.shape[0]) if hasattr(model, "extra_flops") else 0
    return fc.get_total_flops() + extra


def latency_ms(model, example, runs=200, warmup=20, threads=1):
    """Median single-sample CPU latency in ms."""
    torch.set_num_threads(threads)
    model.eval().cpu()
    ts = []
    with torch.no_grad():
        for i in range(warmup + runs):
            t = time.perf_counter(); model(example); dt = time.perf_counter() - t
            if i >= warmup:
                ts.append(dt)
    return float(np.median(ts) * 1e3)
