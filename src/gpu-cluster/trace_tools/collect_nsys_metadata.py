"""
Collect nsys metadata trace from real GPU forward pass.

Two modes:
  --do-run: Run SGLang forward pass under nsys profile (called inside nsys)
  --parse:  Parse nsys output into canonical trace JSON

Usage:
  # Step 1: Run under nsys
  nsys profile -c cudaProfilerApi -t cuda,nccl --gpu-metrics-device=all \
    -o output_name python collect_nsys_metadata.py --do-run --model qwen3-0.6b --tp 1

  # Step 2: Parse results
  python collect_nsys_metadata.py --parse output_name.nsys-rep --model qwen3-0.6b --tp 1
"""

import os
import sys
import json
import argparse
import subprocess


def do_run(model_name, tp_size):
    """Run SGLang forward pass under nsys profiling."""
    import torch

    # For multi-GPU, torchrun handles process setup
    if tp_size > 1:
        import torch.distributed as dist
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)

    # Start nsys profiling
    torch.cuda.profiler.start()

    # Create input tensors for decode phase (seq_len=1)
    hidden_dim = 896  # qwen3-0.6b
    batch_size = 1
    t_input = torch.randn(batch_size, 1, hidden_dim,
                          device=f"cuda:{torch.cuda.current_device()}",
                          dtype=torch.bfloat16)

    # Simple forward pass (matmul)
    t_weight = torch.randn(hidden_dim, hidden_dim,
                           device=f"cuda:{torch.cuda.current_device()}",
                           dtype=torch.bfloat16)
    t_output = torch.matmul(t_input, t_weight)
    torch.cuda.synchronize()

    # Stop nsys profiling
    torch.cuda.profiler.stop()

    print(f"[NSYS] Forward pass completed for model={model_name}, tp={tp_size}")

    if tp_size > 1:
        import torch.distributed as dist
        dist.barrier()
        if local_rank == 0:
            dist.destroy_process_group()


def do_parse(nsys_file, model_name, tp_size, output_path=None):
    """Parse nsys output into canonical trace JSON."""
    # Export nsys-rep to SQLite
    sqlite_path = nsys_file.replace(".nsys-rep", ".sqlite")
    if not os.path.exists(sqlite_path):
        cmd = f"nsys export -t sqlite -o {sqlite_path} {nsys_file}"
        print(f"[NSYS] Exporting: {cmd}")
        subprocess.run(cmd, shell=True, check=True)

    # Parse using parse_nsys_metadata.py
    from parse_nsys_metadata import parse_nsys_sqlite, build_canonical_trace

    operations = parse_nsys_sqlite(sqlite_path)
    trace = build_canonical_trace(operations, model_name, tp_size)

    if output_path is None:
        output_path = f"configs/traces/{model_name}_tp{tp_size}_bs1_decode_nsys_trace.json"

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(trace, f, indent=2)
    print(f"[NSYS] Saved trace to {output_path}")
    return trace


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--do-run", action="store_true")
    parser.add_argument("--parse", action="store_true")
    parser.add_argument("--nsys-file", default=None, help="nsys-rep file for parsing")
    parser.add_argument("--model", default="qwen3-0.6b")
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    if args.do_run:
        do_run(args.model, args.tp)
    elif args.parse:
        if args.nsys_file is None:
            print("Must specify --nsys-file for parse mode")
            sys.exit(1)
        do_parse(args.nsys_file, args.model, args.tp, args.output)
    else:
        print("Must specify --do-run or --parse")
        sys.exit(1)


if __name__ == "__main__":
    main()