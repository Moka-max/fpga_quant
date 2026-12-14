"""
Phase 4A: Market Data Adapter for Python-FPGA Integration.

Connects to Phase 1/2 `DeterministicMarketReplayer` and `OrderBookSnapshot`
without modifying any upstream modules. Converts 5-level order book snapshots
into deterministic fixed-point RTL input vectors while preserving original
timestamps and flagging (never silently discarding) invalid or crossed books.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
import sys
from typing import Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hft.backtesting.deterministic_replay import DeterministicMarketReplayer
from hft.data.schemas.market_data_schemas import OrderBookSnapshot

MAX_U32 = (1 << 32) - 1
PRICE_SCALE = 100  # 1 INR = 100 paise (exact for 0.05 INR NSE tick)


@dataclass(frozen=True)
class RTLInputVector:
    index: int
    symbol: str
    exchange_time_ns: int
    receive_time_ns: int
    sequence_id: int
    valid_in: int
    bid_price_0: int
    ask_price_0: int
    bid_qtys: tuple[int, int, int, int, int]
    ask_qtys: tuple[int, int, int, int, int]
    weights: tuple[int, int, int, int, int]
    window_k: int
    source_note: str = "OK"


def _pad_5_int(vals: Sequence[int], default: int = 0) -> tuple[int, int, int, int, int]:
    padded = [max(0, min(MAX_U32, int(v))) for v in list(vals)[:5]]
    while len(padded) < 5:
        padded.append(default)
    return (padded[0], padded[1], padded[2], padded[3], padded[4])


def _price_to_paise(price: float) -> int:
    if price <= 0.0:
        return 0
    val = int(round(price * PRICE_SCALE))
    return max(0, min(MAX_U32, val))


def load_replay_snapshots(
    data_root: Path,
    session_or_date: str,
    symbols: Optional[list[str]] = None,
    timestamp_mode: str = "exchange",
) -> list[OrderBookSnapshot]:
    """Load chronological OrderBookSnapshots using Phase 1/2 DeterministicMarketReplayer."""
    replayer = DeterministicMarketReplayer(data_root=data_root)
    events = replayer.load_session_events(
        date_str=session_or_date,
        symbols=symbols,
        timestamp_mode=timestamp_mode,
    )
    return [ev.book for ev in events if ev.event_type == "BOOK" and ev.book is not None]


def build_validation_snapshots(num_normal: int = 200, seed: int = 2026) -> list[OrderBookSnapshot]:
    """Build a deterministic test dataset covering valid, zero-volume, crossed, and locked books."""
    base_ns = 1_765_000_000_000_000_000
    snaps: list[OrderBookSnapshot] = [
        # 0: Valid snapshot (PRD example)
        OrderBookSnapshot(
            symbol="NIFTY_TEST", exchange_time_ns=base_ns, receive_time_ns=base_ns + 100_000,
            sequence_id=1,
            bid_prices=[100.00, 99.95, 99.90, 99.85, 99.80],
            bid_quantities=[900, 400, 300, 200, 100],
            ask_prices=[102.00, 102.05, 102.10, 102.15, 102.20],
            ask_quantities=[100, 200, 250, 150, 100],
        ),
        # 1: Zero-volume snapshot (prices valid, quantities=0)
        OrderBookSnapshot(
            symbol="NIFTY_TEST", exchange_time_ns=base_ns + 100_000_000, receive_time_ns=base_ns + 100_100_000,
            sequence_id=2,
            bid_prices=[100.50, 100.45, 100.40, 100.35, 100.30],
            bid_quantities=[0, 0, 0, 0, 0],
            ask_prices=[101.50, 101.55, 101.60, 101.65, 101.70],
            ask_quantities=[0, 0, 0, 0, 0],
        ),
        # 2: Crossed book snapshot (bid > ask)
        OrderBookSnapshot(
            symbol="NIFTY_TEST", exchange_time_ns=base_ns + 200_000_000, receive_time_ns=base_ns + 200_100_000,
            sequence_id=3,
            bid_prices=[102.00, 101.95, 101.90, 101.85, 101.80],
            bid_quantities=[500, 100, 100, 100, 100],
            ask_prices=[100.00, 100.05, 100.10, 100.15, 100.20],
            ask_quantities=[200, 100, 100, 100, 100],
        ),
        # 3: Locked book snapshot (bid == ask)
        OrderBookSnapshot(
            symbol="NIFTY_TEST", exchange_time_ns=base_ns + 300_000_000, receive_time_ns=base_ns + 300_100_000,
            sequence_id=4,
            bid_prices=[101.00, 100.95, 100.90, 100.85, 100.80],
            bid_quantities=[300, 300, 300, 300, 300],
            ask_prices=[101.00, 101.05, 101.10, 101.15, 101.20],
            ask_quantities=[300, 300, 300, 300, 300],
        ),
    ]

    rng = random.Random(seed)
    mid = 24500.00
    for i in range(num_normal):
        idx = len(snaps)
        imb = max(-0.85, min(0.85, rng.gauss(0.0, 0.35)))
        mid = round((mid + 0.15 * imb + rng.gauss(0.0, 0.10)) * 20.0) / 20.0
        half_sp = rng.choice([0.05, 0.05, 0.10, 0.15])
        bb = round((mid - half_sp) * 20.0) / 20.0
        ba = round((bb + 2.0 * half_sp) * 20.0) / 20.0
        bp = [round(bb - 0.05 * l, 2) for l in range(5)]
        ap = [round(ba + 0.05 * l, 2) for l in range(5)]
        base_v = rng.randint(150, 800)
        bq = [max(25, int(base_v * (1.0 + imb) * (1.0 - 0.12 * l))) for l in range(5)]
        aq = [max(25, int(base_v * (1.0 - imb) * (1.0 - 0.12 * l))) for l in range(5)]
        snaps.append(
            OrderBookSnapshot(
                symbol="NIFTY_TEST",
                exchange_time_ns=base_ns + (idx + 1) * 100_000_000,
                receive_time_ns=base_ns + (idx + 1) * 100_000_000 + 150_000,
                sequence_id=idx + 1,
                bid_prices=bp,
                bid_quantities=bq,
                ask_prices=ap,
                ask_quantities=aq,
            )
        )
    return snaps


def snapshots_to_rtl_vectors(
    snapshots: Sequence[OrderBookSnapshot],
    weights: tuple[int, int, int, int, int] = (5, 4, 3, 2, 1),
    window_k: int = 5,
    interleave_invalid_every: int = 0,
) -> list[RTLInputVector]:
    """Convert OrderBookSnapshots into RTLInputVectors without discarding invalid records."""
    vectors: list[RTLInputVector] = []
    for idx, snap in enumerate(snapshots):
        bp0 = _price_to_paise(snap.bid_prices[0]) if snap.bid_prices else 0
        ap0 = _price_to_paise(snap.ask_prices[0]) if snap.ask_prices else 0
        b_qtys = _pad_5_int(snap.bid_quantities)
        a_qtys = _pad_5_int(snap.ask_quantities)

        note = "OK"
        if bp0 == 0 or ap0 == 0:
            note = "ZERO_PRICE"
        elif bp0 >= ap0:
            note = "CROSSED_OR_LOCKED"
        elif sum(b_qtys) + sum(a_qtys) == 0:
            note = "ZERO_VOLUME"

        vectors.append(
            RTLInputVector(
                index=len(vectors),
                symbol=snap.symbol,
                exchange_time_ns=snap.exchange_time_ns,
                receive_time_ns=snap.receive_time_ns,
                sequence_id=snap.sequence_id,
                valid_in=1,
                bid_price_0=bp0,
                ask_price_0=ap0,
                bid_qtys=b_qtys,
                ask_qtys=a_qtys,
                weights=weights,
                window_k=window_k,
                source_note=note,
            )
        )

        if interleave_invalid_every > 0 and (idx + 1) % interleave_invalid_every == 0:
            vectors.append(
                RTLInputVector(
                    index=len(vectors),
                    symbol=snap.symbol,
                    exchange_time_ns=snap.exchange_time_ns,
                    receive_time_ns=snap.receive_time_ns,
                    sequence_id=snap.sequence_id,
                    valid_in=0,
                    bid_price_0=0,
                    ask_price_0=0,
                    bid_qtys=(0, 0, 0, 0, 0),
                    ask_qtys=(0, 0, 0, 0, 0),
                    weights=weights,
                    window_k=window_k,
                    source_note="INVALID_CYCLE",
                )
            )
    return vectors
