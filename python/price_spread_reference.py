"""
Independent Fixed-Point Python Reference for Mid-Price and Spread Calculators.
Matches `verilog/midprice_calculator.v` and `verilog/spread_calculator.v`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import shutil
import subprocess

MAX_U32 = (1 << 32) - 1


def compute_midprice_fixed(bid: int, ask: int) -> tuple[int, int, int]:
    """Return (mid_price_out, valid_out, invalid_err)."""
    if bid == 0 or ask == 0 or bid >= ask:
        return (0, 0, 1)
    return ((bid + ask + 1) >> 1, 1, 0)


def compute_spread_fixed(bid: int, ask: int) -> tuple[int, int, int]:
    """Return (spread_out, valid_out, invalid_err)."""
    if bid == 0 or ask == 0:
        return (0, 0, 1)
    diff = ask - bid
    if bid >= ask:
        return (diff, 0, 1)
    return (diff, 1, 0)


def generate_and_write(project_root: Path, seed: int = 77, random_count: int = 35) -> None:
    rng = random.Random(seed)
    cases = [
        (2450000, 2450010),
        (2450000, 2450005),
        (MAX_U32 - 1, MAX_U32),
        (0, 2450005),
        (2450010, 2450000),
        (2450000, 2450000),
    ]
    for _ in range(random_count):
        if rng.random() < 0.2:
            b = rng.randint(0, MAX_U32)
            a = rng.randint(0, MAX_U32)
        else:
            b = rng.randint(2000000, 2600000)
            a = b + rng.randint(5, 500)
        cases.append((b, a))

    sim_dir = project_root / "sim"
    sim_dir.mkdir(parents=True, exist_ok=True)

    mid_lines = []
    sp_lines = []
    for b, a in cases:
        m, mv, me = compute_midprice_fixed(b, a)
        s, sv, se = compute_spread_fixed(b, a)
        mid_lines.append(f"{b} {a} {m} {mv} {me}")
        sp_lines.append(f"{b} {a} {s} {sv} {se}")

    (sim_dir / "midprice_vectors.txt").write_text("\n".join(mid_lines) + "\n", encoding="utf-8")
    (sim_dir / "spread_vectors.txt").write_text("\n".join(sp_lines) + "\n", encoding="utf-8")
    print(f"Generated {len(cases)} vectors each for midprice and spread.")


def run_sim(project_root: Path, mod_name: str, rtl_file: str, tb_file: str) -> int:
    iverilog = shutil.which("iverilog")
    vvp = shutil.which("vvp")
    if not iverilog or not vvp:
        print(f"[PENDING] iverilog/vvp not found for {mod_name}.")
        return 2

    vvp_out = project_root / "sim" / f"{mod_name}.vvp"
    c_res = subprocess.run(
        [iverilog, "-g2001", "-o", str(vvp_out),
         str(project_root / "verilog" / rtl_file),
         str(project_root / "verilog" / tb_file)],
        cwd=project_root, capture_output=True, text=True,
    )
    if c_res.returncode != 0:
        print(c_res.stdout, c_res.stderr)
        return c_res.returncode

    r_res = subprocess.run([vvp, str(vvp_out)], cwd=project_root, capture_output=True, text=True)
    print(r_res.stdout)
    if r_res.stderr:
        print(r_res.stderr)
    return r_res.returncode


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim", action="store_true")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    generate_and_write(project_root)

    if args.sim:
        rc1 = run_sim(project_root, "midprice_sim", "midprice_calculator.v", "tb_midprice_calculator.v")
        rc2 = run_sim(project_root, "spread_sim", "spread_calculator.v", "tb_spread_calculator.v")
        return max(rc1, rc2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
