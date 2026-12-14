# FPGA-Based Low-Latency Financial Market Data Processing & Quantitative Trading System

B.Tech ECE Semester Project — Phase 3+ workspace, linked to completed Phase 1 & Phase 2 modules in `../hft/`.

## Directory Layout

- `verilog/` — Synthesizable Verilog RTL modules (`obi_calculator.v`, `weighted_obi.v`, `midprice_calculator.v`, `spread_calculator.v`, `momentum_calculator.v`, `signal_generator.v`, `risk_manager.v`, `top_module.v`) and independent testbenches.
- `python/` — Python reference implementations, test-vector generators, replay bridge to `../hft/`, and CPU vs. FPGA benchmarking scripts.
- `sim/` — RTL simulation binaries, test vectors, and `.vcd` waveform captures for GTKWave.
- `docs/` — Module specifications, arithmetic/fixed-point documentation, and verification reports.

## Completed Upstream Phases (Do Not Rewrite)

- **Phase 1 (Market Data Acquisition):** `../hft/data/recorder/shoonya_feed.py`, `../hft/data/recorder/market_recorder.py`, `../hft/backtesting/deterministic_replay.py`
- **Phase 2 (5-Level Order Book Reconstruction):** `../hft/data/schemas/market_data_schemas.py` (`OrderBookSnapshot`), `../hft/data/schemas/futures_schemas.py` (`FuturesBookSnapshot`)
- **Python Microstructure Reference:** `../hft/alpha/microstructure_features.py`
