"""
Phase 5A: Independent Fixed-Point Python Reference for `signal_generator.v`.
Signed 16-bit Q8.8 predictions, configurable thresholds, explicit expiry.
"""

from __future__ import annotations

from dataclasses import dataclass

DIR_HOLD = 0
DIR_BUY = 1
DIR_SELL = 2


@dataclass(frozen=True)
class SignalOutput:
    signal_direction: int
    signal_valid: int
    signal_expiry: int
    signal_confidence_out: int


class SignalGeneratorReference:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.signal_direction = DIR_HOLD
        self.signal_valid = 0
        self.signal_expiry = 0
        self.signal_confidence_out = 0
        self.horizon_counter = 0

    def step(
        self,
        rst: int,
        enable: int,
        feature_valid: int,
        model_prediction: int,
        signal_confidence: int,
        entry_threshold: int,
        min_confidence: int,
        holding_horizon: int,
    ) -> SignalOutput:
        if model_prediction < -32768 or model_prediction > 32767:
            raise ValueError("model_prediction out of signed 16-bit range [-32768, 32767].")

        if rst or not enable or not feature_valid:
            self.reset()
        elif self.horizon_counter > 1:
            self.horizon_counter -= 1
            self.signal_valid = 1
            self.signal_expiry = 0
        elif self.horizon_counter == 1:
            self.horizon_counter = 0
            self.signal_direction = DIR_HOLD
            self.signal_valid = 0
            self.signal_expiry = 1
            self.signal_confidence_out = 0
        else:
            self.signal_expiry = 0
            thresh_ok = (entry_threshold >= 0) and (holding_horizon > 0)
            conf_ok = signal_confidence >= min_confidence
            if thresh_ok and conf_ok and model_prediction > entry_threshold:
                self.signal_direction = DIR_BUY
                self.signal_valid = 1
                self.signal_confidence_out = signal_confidence
                self.horizon_counter = holding_horizon
            elif thresh_ok and conf_ok and model_prediction < -entry_threshold:
                self.signal_direction = DIR_SELL
                self.signal_valid = 1
                self.signal_confidence_out = signal_confidence
                self.horizon_counter = holding_horizon
            else:
                self.signal_direction = DIR_HOLD
                self.signal_valid = 0
                self.signal_confidence_out = 0

        return SignalOutput(
            signal_direction=self.signal_direction,
            signal_valid=self.signal_valid,
            signal_expiry=self.signal_expiry,
            signal_confidence_out=self.signal_confidence_out,
        )
