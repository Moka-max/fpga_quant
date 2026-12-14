"""
Phase 4A: Python-Verilog Simulation Interface (`iverilog` + `vvp`).

Provides deterministic compilation and simulation of `feature_engine.v` via
`tb_feature_stream.v`, capturing return codes, stdout/stderr, and missing-output
errors without claiming physical FPGA execution.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
from typing import Sequence

from market_data_adapter import RTLInputVector


@dataclass(frozen=True)
class SimulationRunResult:
    success: bool
    input_count: int
    output_count: int
    stream_in_path: Path
    stream_out_path: Path
    compile_stdout: str
    compile_stderr: str
    sim_stdout: str
    sim_stderr: str
    error_message: str = ""


def write_rtl_input_file(vectors: Sequence[RTLInputVector], stream_in_path: Path) -> None:
    """Serialize RTLInputVectors into deterministic whitespace-delimited stream_in.txt."""
    stream_in_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for v in vectors:
        cols = [
            v.valid_in,
            v.bid_price_0,
            v.ask_price_0,
            *v.bid_qtys,
            *v.ask_qtys,
            *v.weights,
            v.window_k,
        ]
        lines.append(" ".join(str(x) for x in cols))
    stream_in_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def run_feature_engine_sim(
    project_root: Path,
    vectors: Sequence[RTLInputVector],
    stream_in_path: Optional[Path] = None,
    stream_out_path: Optional[Path] = None,
) -> SimulationRunResult:
    """Compile and run `feature_engine.v` using Icarus Verilog (`iverilog` + `vvp`)."""
    iverilog = shutil.which("iverilog")
    vvp = shutil.which("vvp")
    sim_dir = project_root / "sim"
    in_path = stream_in_path or (sim_dir / "stream_in.txt")
    out_path = stream_out_path or (sim_dir / "stream_out.txt")

    write_rtl_input_file(vectors, in_path)

    if not iverilog or not vvp:
        return SimulationRunResult(
            success=False,
            input_count=len(vectors),
            output_count=0,
            stream_in_path=in_path,
            stream_out_path=out_path,
            compile_stdout="",
            compile_stderr="",
            sim_stdout="",
            sim_stderr="",
            error_message="Icarus Verilog (iverilog/vvp) not found on PATH.",
        )

    vdir = project_root / "verilog"
    vvp_bin = sim_dir / "feature_stream.vvp"
    rtl_files = [
        vdir / "obi_calculator.v",
        vdir / "weighted_obi.v",
        vdir / "midprice_calculator.v",
        vdir / "spread_calculator.v",
        vdir / "microprice_calculator.v",
        vdir / "momentum_calculator.v",
        vdir / "feature_engine.v",
        vdir / "tb_feature_stream.v",
    ]

    c_res = subprocess.run(
        [iverilog, "-g2001", "-o", str(vvp_bin), *(str(f) for f in rtl_files)],
        cwd=project_root,
        capture_output=True,
        text=True,
    )
    if c_res.returncode != 0:
        return SimulationRunResult(
            success=False,
            input_count=len(vectors),
            output_count=0,
            stream_in_path=in_path,
            stream_out_path=out_path,
            compile_stdout=c_res.stdout,
            compile_stderr=c_res.stderr,
            sim_stdout="",
            sim_stderr="",
            error_message=f"iverilog compilation failed (rc={c_res.returncode}).",
        )

    r_res = subprocess.run(
        [vvp, str(vvp_bin)],
        cwd=project_root,
        capture_output=True,
        text=True,
    )
    if r_res.returncode != 0:
        return SimulationRunResult(
            success=False,
            input_count=len(vectors),
            output_count=0,
            stream_in_path=in_path,
            stream_out_path=out_path,
            compile_stdout=c_res.stdout,
            compile_stderr=c_res.stderr,
            sim_stdout=r_res.stdout,
            sim_stderr=r_res.stderr,
            error_message=f"vvp simulation failed (rc={r_res.returncode}).",
        )

    if not out_path.exists():
        return SimulationRunResult(
            success=False,
            input_count=len(vectors),
            output_count=0,
            stream_in_path=in_path,
            stream_out_path=out_path,
            compile_stdout=c_res.stdout,
            compile_stderr=c_res.stderr,
            sim_stdout=r_res.stdout,
            sim_stderr=r_res.stderr,
            error_message=f"Missing simulation output file: {out_path}",
        )

    out_lines = [ln for ln in out_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    err_msg = ""
    ok = len(out_lines) == len(vectors)
    if not ok:
        err_msg = f"Record count mismatch: input={len(vectors)}, output={len(out_lines)}."

    return SimulationRunResult(
        success=ok,
        input_count=len(vectors),
        output_count=len(out_lines),
        stream_in_path=in_path,
        stream_out_path=out_path,
        compile_stdout=c_res.stdout,
        compile_stderr=c_res.stderr,
        sim_stdout=r_res.stdout,
        sim_stderr=r_res.stderr,
        error_message=err_msg,
    )
