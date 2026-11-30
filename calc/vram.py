#!/usr/bin/env python3
"""Estimate how much GPU memory (VRAM) a model needs and list the GPUs it fits on.

No dependencies: standard library only.

Examples:
    python calc/vram.py --params 70 --bits 4
    python calc/vram.py --params 8 --bits 16
    python calc/vram.py --model flux-dev-fp8
    python calc/vram.py --list

Estimates are approximate. Real usage depends on context length, batch size,
framework and settings.
"""
import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")

# Bytes per parameter for LLM weights, plus ~10% for context (KV cache) and buffers.
BYTES_PER_PARAM = {16: 2.0, 8: 1.0, 4: 0.6}
OVERHEAD = 1.10


def llm_vram_gb(params_b, bits):
    """GB needed for an LLM with `params_b` billion parameters at `bits` precision."""
    if bits not in BYTES_PER_PARAM:
        raise ValueError("bits must be 16, 8 or 4")
    # round() first so float noise (e.g. 46.200000000000003) does not add a whole GB
    return math.ceil(round(params_b * BYTES_PER_PARAM[bits] * OVERHEAD, 6))


def load(name):
    with open(os.path.join(DATA, name + ".json"), encoding="utf-8") as f:
        return json.load(f)


def fitting_gpus(gpus, gb):
    """Single GPUs with at least `gb` of memory, smallest first."""
    fit = [g for g in gpus if g["vram_gb"] >= gb]
    return sorted(fit, key=lambda g: (g["vram_gb"], -g["year"], g["name"]))


def multi_gpu_options(gpus, gb, counts=(2, 4, 8)):
    """For models too large for one card: N identical GPUs whose total memory is enough."""
    opts = []
    for g in gpus:
        for n in counts:
            if g["vram_gb"] * n >= gb:
                opts.append((g["vram_gb"] * n, n, g))
                break
    opts.sort(key=lambda o: (o[0], o[1]))
    return opts


def report(gb, gpus, label, note=""):
    print(f"{label}: ~{gb} GB of VRAM (approximate)")
    if note:
        print(f"Note: {note}")
    fit = fitting_gpus(gpus, gb)
    if fit:
        print(f"Fits on {len(fit)} single GPU(s):")
        for g in fit:
            print(f"  {g['name']:<24} {g['vram_gb']:>4} GB  {g['mem_type']:<6} {g['segment']}")
    else:
        print("Does not fit on any single GPU in the list. Multi-GPU options (tensor/pipeline parallel):")
        for total, n, g in multi_gpu_options(gpus, gb)[:6]:
            print(f"  {n} x {g['name']:<24} {total:>5} GB total")
    print("\nRent a GPU that fits: https://vramfarm.com")


def main(argv=None):
    p = argparse.ArgumentParser(description="Estimate VRAM for a model and list GPUs that fit.")
    p.add_argument("--params", type=float, help="LLM size in billions of parameters, e.g. 70")
    p.add_argument("--bits", type=int, choices=(16, 8, 4), default=4,
                   help="weight precision: 16 (fp16/bf16), 8 (int8/fp8) or 4 (4-bit); default 4")
    p.add_argument("--model", help="model id from data/models.json, e.g. llama33-70b")
    p.add_argument("--gb", type=float, help="skip the estimate and check a known size in GB")
    p.add_argument("--list", action="store_true", help="list model ids from data/models.json")
    a = p.parse_args(argv)

    gpus = load("gpus")

    if a.list:
        for m in load("models"):
            print(f"{m['id']:<28} {m['vram_gb']:>4} GB  {m['precision']:<5} {m['name']}")
        return 0

    if a.model:
        models = {m["id"]: m for m in load("models")}
        m = models.get(a.model)
        if m is None:
            print(f"Unknown model id '{a.model}'. Run with --list to see ids.", file=sys.stderr)
            return 2
        report(m["vram_gb"], gpus, f"{m['name']} ({m['precision']})", m.get("notes", ""))
        return 0

    if a.gb is not None:
        report(math.ceil(a.gb), gpus, "Requested")
        return 0

    if a.params is None:
        p.print_help()
        return 1

    gb = llm_vram_gb(a.params, a.bits)
    report(gb, gpus, f"{a.params:g}B parameters at {a.bits}-bit")
    return 0


if __name__ == "__main__":
    sys.exit(main())
