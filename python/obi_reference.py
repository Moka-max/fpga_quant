"""
Independent Fixed-Point Python Reference for Five-Level OBI Calculator.

Matches `verilog/obi_calculator.v`:
  - 5 x 32-bit unsigned bid quantities, 5 x 32-bit unsigned ask quantities
  - 35-bit unsigned accumulators, 36-bit unsigned denominator
  - Signed 18-bit Q2.16 output (1.0 == 65536, -1.0 == -65536)
  - Round-half-away-from-zero
  - Zero-volume error handling (obi_out=0, valid_out=0, zero_vol_err=1)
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
Q_ONE = 1 << Q_FRAC_BITS  # 65536
MAX_U32 = (1 << 32) - 1


@dataclass(frozen=True)
class OBIResult:
    obi_q2_16: int
    valid_out: int
    zero_vol_err: int
    obi_float_quantized: float
    obi_float_exact: float
    abs_error: float


def compute_obi_fixed(
    bid_qtys: Sequence[int],
    ask_qtys: Sequence[int],
) -> OBIResult:
    """Compute exact Q2.16 OBI using integer arithmetic matching Verilog RTL."""
    if len(bid_qtys) != 5 or len(ask_qtys) != 5:
        raise ValueError("Expected exactly 5 bid and 5 ask quantities.")

    for q in (*bid_qtys, *ask_qtys):
        if q < 0 or q > MAX_U32:
            raise ValueError(f"Quantity {q} out of 32-bit unsigned range [0, {MAX_U32}].")

    bid_total = sum(bid_qtys)
    ask_total = sum(ask_qtys)
    denom = bid_total + ask_total

    if denom == 0:
        return OBIResult(
            obi_q2_16=0,
            valid_out=0,
            zero_vol_err=1,
            obi_float_quantized=0.0,
            obi_float_exact=0.0,
            abs_error=0.0,
        )

    sign = bid_total < ask_total
    diff_abs = (ask_total - bid_total) if sign else (bid_total - ask_total)

    # 17-stage fractional restoring divider equivalence (1 int + 16 frac bits)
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

    # Round-half-away-from-zero using remaining division remainder
    if (rem << 1) >= denom:
        quot += 1

    if quot > Q_ONE:
        quot = Q_ONE

    obi_q2_16 = -quot if sign else quot
    obi_quantized = obi_q2_16 / Q_ONE
    obi_exact = (bid_total - ask_total) / denom

    return OBIResult(
        obi_q2_16=obi_q2_16,
        valid_out=1,
        zero_vol_err=0,
        obi_float_quantized=obi_quantized,
        obi_float_exact=obi_exact,
        abs_error=abs(obi_quantized - obi_exact),
    )


def generate_vectors(seed: int = 42, random_count: int = 40) -> list[tuple[list[int], list[int], OBIResult]]:
    """Generate deterministic edge-case and randomized 5-level test vectors."""
    cases: list[tuple[list[int], list[int]]] = [
        ([200, 200, 200, 200, 200], [200, 200, 200, 200, 200]),
        ([500, 400, 300, 200, 100], [300, 200, 250, 150, 100]),
        ([300, 200, 250, 150, 100], [500, 400, 300, 200, 100]),
        ([1000, 0, 0, 0, 0], [0, 0, 0, 0, 0]),
        ([0, 0, 0, 0, 0], [1000, 0, 0, 0, 0]),
        ([0, 0, 0, 0, 0], [0, 0, 0, 0, 0]),
        ([MAX_U32] * 5, [MAX_U32] * 5),
        ([MAX_U32] * 5, [0] * 5),
        ([0] * 5, [MAX_U32] * 5),
        ([131073, 0, 0, 0, 0], [131071, 0, 0, 0, 0]),
        ([131071, 0, 0, 0, 0], [131073, 0, 0, 0, 0]),
        ([65537, 0, 0, 0, 0], [65536, 0, 0, 0, 0]),
    ]

    rng = random.Random(seed)
    for _ in range(random_count):
        if rng.random() < 0.3:
            # Large 32-bit stress vectors
            b = [rng.randint(0, MAX_U32) for _ in range(5)]
            a = [rng.randint(0, MAX_U32) for _ in range(5)]
        else:
            # Realistic NSE futures lot/share quantities
            b = [rng.randint(0, 50000) for _ in range(5)]
            a = [rng.randint(0, 50000) for _ in range(5)]
        cases.append((b, a))

    return [(b, a, compute_obi_fixed(b, a)) for b, a in cases]


def write_vector_file(
    vectors: Iterable[tuple[list[int], list[int], OBIResult]],
    out_path: Path,
) -> float:
    """Write vectors for tb_obi_calculator.v and return max quantization error."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    max_err = 0.0
    lines: list[str] = []
    for b, a, res in vectors:
        max_err = max(max_err, res.abs_error)
        vals = [*b, *a, res.obi_q2_16, res.valid_out, res.zero_vol_err]
        lines.append(" ".join(str(v) for v in vals))
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return max_err


def run_iverilog_sim(project_root: Path) -> int:
    """Compile and run tb_obi_calculator.v via Icarus Verilog if installed."""
    iverilog = shutil.which("iverilog")
    vvp = shutil.which("vvp")
    if not iverilog or not vvp:
        print("[PENDING] Icarus Verilog (iverilog/vvp) not found on PATH. Simulation skipped.")
        return 2

    sim_out = project_root / "sim" / "obi_sim.vvp"
    compile_cmd = [
        iverilog,
        "-g2001",
        "-o",
        str(sim_out),
        str(project_root / "verilog" / "obi_calculator.v"),
        str(project_root / "verilog" / "tb_obi_calculator.v"),
    ]
    print("Compiling:", " ".join(compile_cmd))
    c_res = subprocess.run(compile_cmd, cwd=project_root, capture_output=True, text=True)
    if c_res.returncode != 0:
        print(c_res.stdout)
        print(c_res.stderr)
        return c_res.returncode

    run_cmd = [vvp, str(sim_out)]
    print("Simulating:", " ".join(run_cmd))
    r_res = subprocess.run(run_cmd, cwd=project_root, capture_output=True, text=True)
    print(r_res.stdout)
    if r_res.stderr:
        print(r_res.stderr)
    return r_res.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description="Python Q2.16 reference & RTL test-vector generator.")
    parser.add_argument("--sim", action="store_true", help="Attempt to compile and run Icarus Verilog simulation.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    vec_path = project_root / "sim" / "obi_vectors.txt"
    vectors = generate_vectors()
    max_err = write_vector_file(vectors, vec_path)
    half_lsb = 2.0 ** (-17)

    print(f"Generated {len(vectors)} test vectors -> {vec_path}")
    print(f"Max Q2.16 quantization error: {max_err:.8f} (theoretical 0.5 LSB bound = {half_lsb:.8f})")
    assert max_err <= half_lsb + 1e-12, f"Quantization error {max_err} exceeded 0.5 LSB!"

    if args.sim:
        return run_iverilog_sim(project_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
