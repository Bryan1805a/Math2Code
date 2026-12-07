import torch
import time


def benchmark(device, size, repeats=20):
    A = torch.randn(size, size, device=device)
    B = torch.randn(size, size, device=device)

    # Warm-up
    for _ in range(5):
        C = A @ B

    if device == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()

    for _ in range(repeats):
        C = A @ B

    if device == "cuda":
        torch.cuda.synchronize()

    end = time.perf_counter()

    return (end - start) / repeats


if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available!")

sizes = [128, 512, 1024, 2048, 4096]

for size in sizes:
    cpu_time = benchmark("cpu", size)
    gpu_time = benchmark("cuda", size)

    print(f"\nMatrix size: {size} x {size}")
    print(f"CPU: {cpu_time * 1000:.4f} ms")
    print(f"GPU: {gpu_time * 1000:.4f} ms")
    print(f"Speedup: {cpu_time / gpu_time:.2f}x")
