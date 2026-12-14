"""
Independent Fixed-Point Python Reference for Configurable-Window Momentum Calculator.
Matches `verilog/momentum_calculator.v` (MAX_WINDOW=64).
"""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
import random
import shutil
import subprocess

MAX_WINDOW = 64
MAX_U32 = (1 << 32) - 1


class MomentumReference:
    def __init__(self, max_window: int = MAX_WINDOW) -> None:
        self.max_window = max_window
        self.hist: deque[int] = deque(maxlen=max_window)

    def step(self, valid_in: int, price: int, window_k: int) -> tuple[int, int, int, int]:
        """Return (momentum_out, valid_out, warmup_pending, window_err)."""
        if not valid_in:
            return (0, 0, 0, 0)
        if window_k < 1 or window_k > self.max_window:
            return (0, 0, 0, 1)

        if len(self.hist) >= window_k:
            mom = price - self.hist[window_k - 1]
            res = (mom, 1, 0, 0)
        else:
            res = (0, 0, 1, 0)

        self.hist.appendleft(price)
        return res


def generate_and_write(project_root: Path, seed: int = 303, steps: int = 50) -> None:
    rng = random.Random(seed)
    ref = MomentumReference()
    lines = []

    # Include max 32-bit swing + normal NIFTY prices + interleaved invalid cycles
    seq = [
        (1, 0, 5),
        (1, MAX_U32, 5),
        (1, 2450000, 5),
        (0, 9999999, 5),
        (1, 2450020, 5),
        (1, 2450050, 5),
        (1, 2450100, 5),  # 2450100 - 0
        (1, 2449900, 5),  # 2449900 - MAX_U32 (negative 33-bit signed)
    ]
    for _ in range(steps):
        vin = 0 if rng.random() < 0.1 else 1
        p = rng.randint(2400000, 2500000)
        k = rng.choice([1, 3, 5, 10, 20])
        seq.append((vin, p, k))

    for vin, p, k in seq:
        m, v, wp, we = ref.step(vin, p, k)
        lines.append(f"{vin} {p} {k} {m} {v} {wp} {we}")

    sim_dir = project_root / "sim"
    sim_dir.mkdir(parents=True, exist_ok=True)
    (sim_dir / "momentum_vectors.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Generated {len(seq)} momentum sequence steps.")


def run_sim(project_root: Path) -> int:
    iverilog = shutil.which("iverilog")
    vvp = shutil.which("vvp")
    if not iverilog or not vvp:
        print("[PENDING] iverilog/vvp not found.")
        return 2

    vvp_out = project_root / "sim" / "momentum_sim.vvp"
    c_res = subprocess.run(
        [iverilog, "-g2001", "-o", str(vvp_out),
         str(project_root / "verilog" / "momentum_calculator.v"),
         str(project_root / "verilog" / "tb_momentum_calculator.v")],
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
