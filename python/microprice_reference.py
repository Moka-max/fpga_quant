"""
Independent Fixed-Point Python Reference for Stoikov Microprice Calculator.
Matches `verilog/microprice_calculator.v`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import shutil
import subprocess

MAX_U32 = (1 << 32) - 1


def compute_microprice_fixed(bp: int, ap: int, bq: int, aq: int) -> tuple[int, int, int]:
    """Return (microprice_out, valid_out, invalid_err) matching RTL."""
    denom = bq + aq
    if bp == 0 or ap == 0 or bp >= ap or denom == 0:
        return (0, 0, 1)
    spread = ap - bp
    offset = (spread * bq + (denom >> 1)) // denom
    return (bp + offset, 1, 0)


def generate_and_write(project_root: Path, seed: int = 202, random_count: int = 35) -> None:
    rng = random.Random(seed)
    cases = [
        (10000, 10200, 900, 100),
        (2450000, 2450010, 500, 500),
        (2450000, 2450010, 500, 0),
        (2450000, 2450010, 0, 500),
        (2450000, 2450010, 0, 0),
        (2450010, 2450000, 500, 500),
        (MAX_U32 - 255, MAX_U32, MAX_U32, MAX_U32),
    ]
    for _ in range(random_count):
        if rng.random() < 0.2:
            bp = rng.randint(1, MAX_U32 - 1000)
            ap = bp + rng.randint(1, 1000)
            bq = rng.randint(0, MAX_U32)
            aq = rng.randint(0, MAX_U32)
        else:
            bp = rng.randint(2000000, 2600000)
            ap = bp + rng.randint(5, 500)
            bq = rng.randint(50, 50000)
            aq = rng.randint(50, 50000)
        cases.append((bp, ap, bq, aq))

    sim_dir = project_root / "sim"
    sim_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for bp, ap, bq, aq in cases:
        mp, v, e = compute_microprice_fixed(bp, ap, bq, aq)
        lines.append(f"{bp} {ap} {bq} {aq} {mp} {v} {e}")
    (sim_dir / "microprice_vectors.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Generated {len(cases)} microprice test vectors.")


def run_sim(project_root: Path) -> int:
    iverilog = shutil.which("iverilog")
    vvp = shutil.which("vvp")
    if not iverilog or not vvp:
        print("[PENDING] iverilog/vvp not found.")
        return 2

    vvp_out = project_root / "sim" / "microprice_sim.vvp"
    c_res = subprocess.run(
        [iverilog, "-g2001", "-o", str(vvp_out),
         str(project_root / "verilog" / "microprice_calculator.v"),
         str(project_root / "verilog" / "tb_microprice_calculator.v")],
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
    return run_sim(project_root) if args.sim else 0


if __name__ == "__main__":
    raise SystemExit(main())
