"""
Phase 5B: Independent Fixed-Point Python Reference for `risk_manager.v`.
Enforces max order quantity, max absolute inventory, daily loss limit,
invalid input rejection, and latched emergency kill switch.
"""

from __future__ import annotations

from dataclasses import dataclass

DIR_HOLD = 0
DIR_BUY = 1
DIR_SELL = 2

STATUS_OK = 0
STATUS_KILL_LATCHED = 1
STATUS_DAILY_LOSS = 2
STATUS_INVALID_INPUT = 3
STATUS_ORDER_QTY_LIMIT = 4
STATUS_INVENTORY_LIMIT = 5
STATUS_DISABLED = 6


@dataclass(frozen=True)
class RiskOutput:
    approved_direction: int
    approved_quantity: int
    order_approved: int
    kill_switch: int
    risk_status: int


class RiskManagerReference:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.approved_direction = DIR_HOLD
        self.approved_quantity = 0
        self.order_approved = 0
        self.kill_switch = 0
        self.risk_status = STATUS_OK

    def step(
        self,
        rst: int,
        trading_enable: int,
        emergency_stop: int,
        proposed_direction: int,
        proposed_quantity: int,
        current_inventory: int,
        realized_pnl: int,
        unrealized_pnl: int,
        signal_valid: int,
        max_order_qty: int,
        max_abs_inventory: int,
        min_pnl_limit: int,
    ) -> RiskOutput:
        if rst:
            self.reset()
        else:
            prev_kill = bool(self.kill_switch)
            total_pnl = realized_pnl + unrealized_pnl
            loss_breach = total_pnl <= min_pnl_limit
            kill_now = prev_kill or bool(emergency_stop) or loss_breach
            if emergency_stop or loss_breach:
                self.kill_switch = 1

            if proposed_direction == DIR_BUY:
                proj_inv = current_inventory + proposed_quantity
            elif proposed_direction == DIR_SELL:
                proj_inv = current_inventory - proposed_quantity
            else:
                proj_inv = current_inventory

            dir_valid = proposed_direction in (DIR_BUY, DIR_SELL)
            input_valid = bool(signal_valid) and dir_valid and (proposed_quantity > 0)
            qty_ok = proposed_quantity <= max_order_qty
            inv_ok = abs(proj_inv) <= max_abs_inventory

            if kill_now:
                self.approved_direction = DIR_HOLD
                self.approved_quantity = 0
                self.order_approved = 0
                self.risk_status = STATUS_DAILY_LOSS if (loss_breach and not prev_kill) else STATUS_KILL_LATCHED
            elif not trading_enable:
                self.approved_direction = DIR_HOLD
                self.approved_quantity = 0
                self.order_approved = 0
                self.risk_status = STATUS_DISABLED
            elif not input_valid:
                self.approved_direction = DIR_HOLD
                self.approved_quantity = 0
                self.order_approved = 0
                self.risk_status = STATUS_INVALID_INPUT
            elif not qty_ok:
                self.approved_direction = DIR_HOLD
                self.approved_quantity = 0
                self.order_approved = 0
                self.risk_status = STATUS_ORDER_QTY_LIMIT
            elif not inv_ok:
                self.approved_direction = DIR_HOLD
                self.approved_quantity = 0
                self.order_approved = 0
                self.risk_status = STATUS_INVENTORY_LIMIT
            else:
                self.approved_direction = proposed_direction
                self.approved_quantity = proposed_quantity
                self.order_approved = 1
                self.risk_status = STATUS_OK

        return RiskOutput(
            approved_direction=self.approved_direction,
            approved_quantity=self.approved_quantity,
            order_approved=self.order_approved,
            kill_switch=self.kill_switch,
            risk_status=self.risk_status,
        )
