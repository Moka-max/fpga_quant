"""
Independent Python Reference & Integration Runner for Unified `feature_engine.v`.

Combines all 6 independent fixed-point references in cycle-accurate order,
generates `sim/feature_engine_vectors.txt`, and compiles/simulates the full
7-file RTL hierarchy with Icarus Verilog.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import shutil
import subprocess

from obi_reference import compute_obi_fixed
from wobi_reference import compute_wobi_fixed
from price_spread_reference import compute_midprice_fixed, compute_spread_fixed
from microprice_reference import compute_microprice_fixed
from momentum_reference import MomentumReference

MAX_U32 = (1 << 32) - 1


def generate_streaming_vectors(project_root: Path, seed: int = 404, random_steps: int = 60) -> int:
    rng = random.Random(seed)
    mom_ref = MomentumReference(max_window=64)

    # Curated edge-case sequence followed by randomized back-to-back market stream
    steps: list[tuple[int, int, int, list[int], list[int], list[int], int]] = [
        # 0: Warmup 1 (k=3) — PRD microprice example (100.00 / 102.00, Qb=900, Qa=100)
        (1, 10000, 10200, [900, 400, 300, 200, 100], [100, 200, 250, 150, 100], [5, 4, 3, 2, 1], 3),
        # 1: Invalid cycle interleaved (must NOT advance momentum history)
        (0, 99999, 99999, [100] * 5, [100] * 5, [5, 4, 3, 2, 1], 3),
        # 2: Zero-volume book (midprice & spread valid; OBI/WOBI/Microprice error!)
        (1, 10050, 10150, [0] * 5, [0] * 5, [5, 4, 3, 2, 1], 3),
        # 3: Crossed book (OBI/WOBI valid; midprice/spread/microprice error; momentum NOT updated!)
        (1, 10200, 10000, [500, 100, 100, 100, 100], [200, 100, 100, 100, 100], [5, 4, 3, 2, 1], 3),
        # 4: Locked book (bid == ask)
        (1, 10100, 10100, [300] * 5, [300] * 5, [5, 4, 3, 2, 1], 3),
        # 5: Warmup 3 (valid midprice #3: (10100+10200)/2 = 10150)
        (1, 10100, 10200, [600, 400, 200, 100, 50], [300, 200, 150, 100, 50], [5, 4, 3, 2, 1], 3),
        # 6: First valid momentum! (mid=10250 - 10100 = +150)
        (1, 10200, 10300, [800, 300, 200, 100, 50], [400, 200, 150, 100, 50], [5, 4, 3, 2, 1], 3),
        # 7: Max 32-bit quantities stress
        (1, MAX_U32 - 200, MAX_U32, [MAX_U32] * 5, [MAX_U32] * 5, [255] * 5, 3),
        # 8: Window error (window_k = 0)
        (1, 2450000, 2450010, [500] * 5, [400] * 5, [5, 4, 3, 2, 1], 0),
    ]

    for _ in range(random_steps):
        vin = 0 if rng.random() < 0.1 else 1
        bp = rng.randint(2400000, 2500000)
        ap = bp + rng.randint(5, 300)
        b = [rng.randint(0, 20000) for _ in range(5)]
        a = [rng.randint(0, 20000) for _ in range(5)]
        w = [5, 4, 3, 2, 1]
        k = rng.choice([1, 3, 5])
        steps.append((vin, bp, ap, b, a, w, k))

    lines: list[str] = []
    for vin, bp, ap, b, a, w, k in steps:
        if not vin:
            obi_o, obi_v, obi_e = 0, 0, 0
            wobi_o, wobi_v, wobi_e = 0, 0, 0
            mid_o, mid_v, mid_e = 0, 0, 0
            sp_o, sp_v, sp_e = 0, 0, 0
            mp_o, mp_v, mp_e = 0, 0, 0
            mom_o, mom_v, mom_wp, mom_we = mom_ref.step(0, 0, k)
        else:
            r_obi = compute_obi_fixed(b, a)
            obi_o, obi_v, obi_e = r_obi.obi_q2_16, r_obi.valid_out, r_obi.zero_vol_err

            r_wobi = compute_wobi_fixed(b, a, w)
            wobi_o, wobi_v, wobi_e = r_wobi.wobi_q2_16, r_wobi.valid_out, r_wobi.zero_vol_err

            mid_o, mid_v, mid_e = compute_midprice_fixed(bp, ap)
            sp_o, sp_v, sp_e = compute_spread_fixed(bp, ap)
            mp_o, mp_v, mp_e = compute_microprice_fixed(bp, ap, b[0], a[0])
            mom_o, mom_v, mom_wp, mom_we = mom_ref.step(mid_v, mid_o, k)

        in_cols = [vin, bp, ap, *b, *a, *w, k]
        out_cols = [
            vin,
            obi_o, obi_v, obi_e,
            wobi_o, wobi_v, wobi_e,
            mid_o, mid_v, mid_e,
            sp_o, sp_v, sp_e,
            mp_o, mp_v, mp_e,
            mom_o, mom_v, mom_wp, mom_we,
        ]
        lines.append(" ".join(str(x) for x in in_cols) + " | " + " ".join(str(x) for x in out_cols))

    out_path = project_root / "sim" / "feature_engine_vectors.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Generated {len(steps)} unified feature engine stream cycles -> {out_path}")
    return len(steps)


def run_sim(project_root: Path) -> int:
    iverilog = shutil.which("iverilog")
    vvp = shutil.which("vvp")
    if not iverilog or not vvp:
        print("[PENDING] iverilog/vvp not found.")
        return 2

    vdir = project_root / "verilog"
    vvp_out = project_root / "sim" / "feature_engine_sim.vvp"
    rtl_files = [
        vdir / "obi_calculator.v",
        vdir / "weighted_obi.v",
        vdir / "midprice_calculator.v",
        vdir / "spread_calculator.v",
        vdir / "microprice_calculator.v",
        vdir / "momentum_calculator.v",
        vdir / "feature_engine.v",
        vdir / "tb_feature_engine.v",
    ]
    c_res = subprocess.run(
        [iverilog, "-g2001", "-o", str(vvp_out), *(str(f) for f in rtl_files)],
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
    generate_streaming_vectors(project_root)
    return run_sim(project_root) if args.sim else 0


if __name__ == "__main__":
    raise SystemExit(main())
