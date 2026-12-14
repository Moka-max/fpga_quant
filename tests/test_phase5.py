"""
Phase 5A & 5B: Automated Python-vs-Verilog Verification Suite.

Tests:
  - Positive & negative predictions
  - 16-bit signed boundary conditions (-32768, +32767)
  - Invalid features, horizon expiry, and reset
  - Max order quantity, max inventory, daily loss limit, latched emergency kill switch
  - Simultaneous signal + risk events and 150 randomized cycles per module
"""

from __future__ import annotations

from pathlib import Path
import random
import shutil
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PY_DIR = PROJECT_ROOT / "python"
if str(PY_DIR) not in sys.path:
    sys.path.insert(0, str(PY_DIR))

from risk_manager_reference import DIR_BUY, DIR_HOLD, DIR_SELL, RiskManagerReference
from signal_generator_reference import SignalGeneratorReference


def generate_siggen_vectors(out_path: Path, seed: int = 501) -> int:
    ref = SignalGeneratorReference()
    rng = random.Random(seed)
    steps: list[tuple[int, int, int, int, int, int, int, int]] = [
        # (rst, en, fv, pred, conf, eth, mconf, hor)
        (1, 0, 0, 0, 0, 64, 128, 3),
        (0, 1, 0, 500, 300, 64, 128, 3),      # invalid feature -> HOLD
        (0, 1, 1, 200, 200, 64, 128, 3),      # BUY triggers (hor=3)
        (0, 1, 1, -500, 200, 64, 128, 3),     # held cycle 2
        (0, 1, 1, -500, 200, 64, 128, 3),     # held cycle 1
        (0, 1, 1, 0, 200, 64, 128, 3),        # explicit expiry pulse
        (0, 1, 1, -32768, 255, 64, 128, 2),   # 16-bit min boundary SELL
        (0, 1, 1, 0, 0, 64, 128, 2),          # hold
        (0, 1, 1, 0, 0, 64, 128, 2),          # expiry
        (0, 1, 1, 32767, 255, 64, 128, 1),    # 16-bit max boundary BUY
        (0, 1, 1, 0, 0, 64, 128, 1),          # expiry
        (1, 1, 1, 500, 255, 64, 128, 3),      # reset
    ]
    for _ in range(150):
        rst = 1 if rng.random() < 0.05 else 0
        en = 0 if rng.random() < 0.05 else 1
        fv = 0 if rng.random() < 0.10 else 1
        pred = rng.randint(-32768, 32767)
        conf = rng.randint(0, 512)
        steps.append((rst, en, fv, pred, conf, 64, 128, rng.choice([1, 2, 3])))

    lines = []
    for args in steps:
        out = ref.step(*args)
        lines.append(" ".join(str(x) for x in [*args, out.signal_direction, out.signal_valid, out.signal_expiry, out.signal_confidence_out]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


def generate_risk_vectors(out_path: Path, seed: int = 502) -> int:
    ref = RiskManagerReference()
    rng = random.Random(seed)
    steps: list[tuple[int, int, int, int, int, int, int, int, int, int, int, int]] = [
        # (rst, ten, estop, pdir, pqty, cinv, rpnl, upnl, sval, mqty, minv, plim)
        (1, 0, 0, DIR_HOLD, 0, 0, 0, 0, 0, 5, 10, -5000),
        (0, 1, 0, DIR_BUY, 3, 2, 100, 50, 1, 5, 10, -5000),       # approved
        (0, 1, 0, DIR_BUY, 6, 2, 100, 50, 1, 5, 10, -5000),       # qty > max_order_qty
        (0, 1, 0, DIR_BUY, 5, 8, 100, 50, 1, 5, 10, -5000),       # |8+5| > 10 inv limit
        (0, 1, 0, DIR_SELL, 5, -8, 100, 50, 1, 5, 10, -5000),     # |-8-5| > 10 inv limit
        (0, 1, 0, DIR_BUY, 2, 0, 100, 50, 0, 5, 10, -5000),       # invalid signal
        (0, 0, 0, DIR_BUY, 2, 0, 100, 50, 1, 5, 10, -5000),       # disabled
        (0, 1, 0, DIR_BUY, 2, 0, -4000, -1000, 1, 5, 10, -5000),  # daily loss breach -> kill
        (0, 1, 0, DIR_BUY, 2, 0, 0, 0, 1, 5, 10, -5000),          # kill stays latched!
        (1, 1, 0, DIR_HOLD, 0, 0, 0, 0, 0, 5, 10, -5000),         # reset clears kill
        (0, 1, 1, DIR_BUY, 2, 0, 0, 0, 1, 5, 10, -5000),          # emergency stop -> kill
        (0, 1, 0, DIR_BUY, 2, 0, 0, 0, 1, 5, 10, -5000),          # latched
        (1, 0, 0, DIR_HOLD, 0, 0, 0, 0, 0, 5, 10, -5000),         # reset
    ]
    for _ in range(150):
        rst = 1 if rng.random() < 0.08 else 0
        ten = 0 if rng.random() < 0.08 else 1
        estop = 1 if rng.random() < 0.04 else 0
        pdir = rng.choice([DIR_HOLD, DIR_BUY, DIR_SELL])
        pqty = rng.randint(0, 8)
        cinv = rng.randint(-10, 10)
        rpnl = rng.randint(-4000, 4000)
        upnl = rng.randint(-2000, 2000)
        sval = 0 if rng.random() < 0.15 else 1
        steps.append((rst, ten, estop, pdir, pqty, cinv, rpnl, upnl, sval, 5, 10, -5000))

    lines = []
    for args in steps:
        out = ref.step(*args)
        lines.append(" ".join(str(x) for x in [*args, out.approved_direction, out.approved_quantity, out.order_approved, out.kill_switch, out.risk_status]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


def _run_tb(rtl_name: str, tb_name: str, sim_name: str) -> None:
    iverilog = shutil.which("iverilog")
    vvp = shutil.which("vvp")
    assert iverilog and vvp, "iverilog/vvp must be on PATH."
    vvp_out = PROJECT_ROOT / "sim" / f"{sim_name}.vvp"
    c_res = subprocess.run(
        [iverilog, "-g2001", "-o", str(vvp_out),
         str(PROJECT_ROOT / "rtl" / rtl_name),
         str(PROJECT_ROOT / "testbenches" / tb_name)],
        cwd=PROJECT_ROOT, capture_output=True, text=True,
    )
    assert c_res.returncode == 0, f"Compile failed: {c_res.stderr}"
    r_res = subprocess.run([vvp, str(vvp_out)], cwd=PROJECT_ROOT, capture_output=True, text=True)
    print(r_res.stdout.strip())
    assert r_res.returncode == 0, f"Simulation failed: {r_res.stdout}\n{r_res.stderr}"


def test_signal_generator_rtl_matches_python() -> None:
    n = generate_siggen_vectors(PROJECT_ROOT / "sim" / "siggen_vectors.txt")
    assert n == 162
    _run_tb("signal_generator.v", "tb_signal_generator.v", "siggen_sim")


def test_risk_manager_rtl_matches_python() -> None:
    n = generate_risk_vectors(PROJECT_ROOT / "sim" / "risk_vectors.txt")
    assert n == 163
    _run_tb("risk_manager.v", "tb_risk_manager.v", "risk_sim")


if __name__ == "__main__":
    test_signal_generator_rtl_matches_python()
    test_risk_manager_rtl_matches_python()
