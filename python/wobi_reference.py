"""
Independent Fixed-Point Python Reference for Weighted OBI Calculator.

Supports configurable 8-bit integer weights (default linear [5, 4, 3, 2, 1])
without modifying existing research code in `hft/alpha/microstructure_features.py`.
Matches `verilog/weighted_obi.v` (Q2.16, round-half-away-from-zero).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import random
import shutil
import subprocess
from typing import Iterable, Sequence

Q_FRAC_BITS = 16
Q_ONE = 1 << Q_FRAC_BITS
MAX_U32 = (1 << 32) - 1
DEFAULT_WEIGHTS = (5, 4, 3, 2, 1)


@dataclass(frozen=True)
class WOBIResult:
    wobi_q2_16: int
    valid_out: int
    zero_vol_err: int
    wobi_float_quantized: float
    wobi_float_exact: float
    abs_error: float


def compute_wobi_fixed(
    bid_qtys: Sequence[int],
    ask_qtys: Sequence[int],
    weights: Sequence[int] = DEFAULT_WEIGHTS,
) -> WOBIResult:
    """Compute exact Q2.16 Weighted OBI matching Verilog RTL."""
    if len(bid_qtys) != 5 or len(ask_qtys) != 5 or len(weights) != 5:
        raise ValueError("Expected 5 bid quantities, 5 ask quantities, and 5 weights.")

    for q in (*bid_qtys, *ask_qtys):
        if q < 0 or q > MAX_U32:
            raise ValueError(f"Quantity {q} out of 32-bit unsigned range.")
    for w in weights:
        if w < 0 or w > 255:
            raise ValueError(f"Weight {w} out of 8-bit unsigned range [0, 255].")

    wbid_total = sum(w * b for w, b in zip(weights, bid_qtys))
    wask_total = sum(w * a for w, a in zip(weights, ask_qtys))
    denom = wbid_total + wask_total

    if denom == 0:
        return WOBIResult(0, 0, 1, 0.0, 0.0, 0.0)

    sign = wbid_total < wask_total
    diff_abs = (wask_total - wbid_total) if sign else (wbid_total - wask_total)

    rem = diff_abs
    quot = 1 if rem >= denom else 0
    if quot:
        rem -= denom

    for _ in range(Q_FRAC_BITS):
        rem <<= 1
        quot <<= 1
        if rem >= denom:
            rem -= denom
            quot |= 1

    if (rem << 1) >= denom:
        quot += 1
    if quot > Q_ONE:
        quot = Q_ONE

    wobi_q2_16 = -quot if sign else quot
    wobi_quantized = wobi_q2_16 / Q_ONE
    wobi_exact = (wbid_total - wask_total) / denom

    return WOBIResult(
        wobi_q2_16=wobi_q2_16,
        valid_out=1,
        zero_vol_err=0,
        wobi_float_quantized=wobi_quantized,
        wobi_float_exact=wobi_exact,
        abs_error=abs(wobi_quantized - wobi_exact),
    )


def generate_vectors(seed: int = 101, random_count: int = 40) -> list[tuple[list[int], list[int], list[int], WOBIResult]]:
    cases: list[tuple[list[int], list[int], list[int]]] = [
        ([100] * 5, [100] * 5, [5, 4, 3, 2, 1]),
        ([500, 0, 0, 0, 0], [0, 0, 0, 0, 500], [5, 4, 3, 2, 1]),
        ([0] * 5, [100, 200, 300, 400, 500], [5, 4, 3, 2, 1]),
        ([0] * 5, [0] * 5, [5, 4, 3, 2, 1]),
        ([100] * 5, [100] * 5, [0] * 5),
        ([MAX_U32] * 5, [MAX_U32] * 5, [255] * 5),
        ([MAX_U32] * 5, [0] * 5, [255] * 5),
    ]
    rng = random.Random(seed)
    for _ in range(random_count):
        if rng.random() < 0.25:
            b = [rng.randint(0, MAX_U32) for _ in range(5)]
            a = [rng.randint(0, MAX_U32) for _ in range(5)]
            w = [rng.randint(1, 255) for _ in range(5)]
        else:
            b = [rng.randint(0, 50000) for _ in range(5)]
            a = [rng.randint(0, 50000) for _ in range(5)]
            w = [5, 4, 3, 2, 1]
        cases.append((b, a, w))
    return [(b, a, w, compute_wobi_fixed(b, a, w)) for b, a, w in cases]


def write_vector_file(
    vectors: Iterable[tuple[list[int], list[int], list[int], WOBIResult]],
    out_path: Path,
) -> float:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    max_err = 0.0
    lines: list[str] = []
    for b, a, w, res in vectors:
        max_err = max(max_err, res.abs_error)
        vals = [*b, *a, *w, res.wobi_q2_16, res.valid_out, res.zero_vol_err]
        lines.append(" ".join(str(v) for v in vals))
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return max_err


def run_iverilog_sim(project_root: Path) -> int:
    iverilog = shutil.which("iverilog")
    vvp = shutil.which("vvp")
    if not iverilog or not vvp:
        print("[PENDING] Icarus Verilog (iverilog/vvp) not found on PATH.")
        return 2

    sim_out = project_root / "sim" / "wobi_sim.vvp"
    compile_cmd = [
        iverilog,
        "-g2001",
        "-o",
        str(sim_out),
        str(project_root / "verilog" / "weighted_obi.v"),
        str(project_root / "verilog" / "tb_weighted_obi.v"),
    ]
    print("Compiling:", " ".join(compile_cmd))
    c_res = subprocess.run(compile_cmd, cwd=project_root, capture_output=True, text=True)
    if c_res.returncode != 0:
        print(c_res.stdout)
        print(c_res.stderr)
        return c_res.returncode

    r_res = subprocess.run([vvp, str(sim_out)], cwd=project_root, capture_output=True, text=True)
    print(r_res.stdout)
    if r_res.stderr:
        print(r_res.stderr)
    return r_res.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description="Python Q2.16 WOBI reference & RTL simulation runner.")
    parser.add_argument("--sim", action="store_true", help="Compile and run Icarus Verilog simulation.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    vec_path = project_root / "sim" / "wobi_vectors.txt"
    vectors = generate_vectors()
    max_err = write_vector_file(vectors, vec_path)
    half_lsb = 2.0 ** (-17)

    print(f"Generated {len(vectors)} WOBI test vectors -> {vec_path}")
    print(f"Max Q2.16 quantization error: {max_err:.8f} (theoretical 0.5 LSB bound = {half_lsb:.8f})")
    assert max_err <= half_lsb + 1e-12

    if args.sim:
        return run_iverilog_sim(project_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
