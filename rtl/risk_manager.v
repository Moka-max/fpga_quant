`timescale 1ns / 1ps

// =============================================================================
// Module: risk_manager (Phase 5B)
// Target: Tang Nano 20K (Gowin GW2AR-18 @ 27 MHz), Verilog-2001
// Description:
//   Independent pre-trade risk gate with final authority over signal_generator.
//   Enforces max order quantity, max absolute inventory, daily PnL loss limit,
//   invalid-input rejection, and latched emergency kill switch.
// =============================================================================

module risk_manager (
    input  wire               clk,
    input  wire               rst,                // Synchronous active-high reset
    input  wire               trading_enable,
    input  wire               emergency_stop,
    input  wire         [1:0] proposed_direction, // 00=HOLD, 01=BUY, 10=SELL
    input  wire        [15:0] proposed_quantity,
    input  wire signed [15:0] current_inventory,
    input  wire signed [31:0] realized_pnl,
    input  wire signed [31:0] unrealized_pnl,
    input  wire               signal_valid,
    input  wire        [15:0] max_order_qty,
    input  wire        [15:0] max_abs_inventory,
    input  wire signed [31:0] min_pnl_limit,      // e.g. -5000 (triggers when total_pnl <= min_pnl_limit)
    output reg          [1:0] approved_direction,
    output reg         [15:0] approved_quantity,
    output reg                order_approved,
    output reg                kill_switch,
    output reg          [3:0] risk_status
);

    localparam [1:0] DIR_HOLD = 2'b00;
    localparam [1:0] DIR_BUY  = 2'b01;
    localparam [1:0] DIR_SELL = 2'b10;

    localparam [3:0] STATUS_OK              = 4'd0;
    localparam [3:0] STATUS_KILL_LATCHED    = 4'd1;
    localparam [3:0] STATUS_DAILY_LOSS      = 4'd2;
    localparam [3:0] STATUS_INVALID_INPUT   = 4'd3;
    localparam [3:0] STATUS_ORDER_QTY_LIMIT = 4'd4;
    localparam [3:0] STATUS_INVENTORY_LIMIT = 4'd5;
    localparam [3:0] STATUS_DISABLED        = 4'd6;

    // 33-bit signed total PnL (overflow-free)
    wire signed [32:0] total_pnl     = {realized_pnl[31], realized_pnl} + {unrealized_pnl[31], unrealized_pnl};
    wire signed [32:0] pnl_limit_ext = {min_pnl_limit[31], min_pnl_limit};
    wire               loss_breach   = (total_pnl <= pnl_limit_ext);
    wire               kill_now      = kill_switch || emergency_stop || loss_breach;

    // 17-bit signed projected inventory (overflow-free)
    wire signed [16:0] inv_ext  = {current_inventory[15], current_inventory};
    wire signed [16:0] qty_ext  = {1'b0, proposed_quantity};
    wire signed [16:0] proj_inv = (proposed_direction == DIR_BUY)  ? (inv_ext + qty_ext) :
                                  (proposed_direction == DIR_SELL) ? (inv_ext - qty_ext) : inv_ext;
    wire        [16:0] abs_proj_inv = proj_inv[16] ? (~proj_inv + 17'd1) : proj_inv;

    wire dir_valid   = (proposed_direction == DIR_BUY) || (proposed_direction == DIR_SELL);
    wire input_valid = signal_valid && dir_valid && (proposed_quantity > 16'd0);
    wire qty_ok      = (proposed_quantity <= max_order_qty);
    wire inv_ok      = (abs_proj_inv <= {1'b0, max_abs_inventory});

    always @(posedge clk) begin
        if (rst) begin
            approved_direction <= DIR_HOLD;
            approved_quantity  <= 16'd0;
            order_approved     <= 1'b0;
            kill_switch        <= 1'b0;
            risk_status        <= STATUS_OK;
        end else begin
            if (emergency_stop || loss_breach) begin
                kill_switch <= 1'b1;
            end

            if (kill_now) begin
                approved_direction <= DIR_HOLD;
                approved_quantity  <= 16'd0;
                order_approved     <= 1'b0;
                risk_status        <= (loss_breach && !kill_switch) ? STATUS_DAILY_LOSS : STATUS_KILL_LATCHED;
            end else if (!trading_enable) begin
                approved_direction <= DIR_HOLD;
                approved_quantity  <= 16'd0;
                order_approved     <= 1'b0;
                risk_status        <= STATUS_DISABLED;
            end else if (!input_valid) begin
                approved_direction <= DIR_HOLD;
                approved_quantity  <= 16'd0;
                order_approved     <= 1'b0;
                risk_status        <= STATUS_INVALID_INPUT;
            end else if (!qty_ok) begin
                approved_direction <= DIR_HOLD;
                approved_quantity  <= 16'd0;
                order_approved     <= 1'b0;
                risk_status        <= STATUS_ORDER_QTY_LIMIT;
            end else if (!inv_ok) begin
                approved_direction <= DIR_HOLD;
                approved_quantity  <= 16'd0;
                order_approved     <= 1'b0;
                risk_status        <= STATUS_INVENTORY_LIMIT;
            end else begin
                approved_direction <= proposed_direction;
                approved_quantity  <= proposed_quantity;
                order_approved     <= 1'b1;
                risk_status        <= STATUS_OK;
            end
        end
    end

endmodule
