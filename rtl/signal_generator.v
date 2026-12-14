`timescale 1ns / 1ps

// =============================================================================
// Module: signal_generator (Phase 5A)
// Target: Tang Nano 20K (Gowin GW2AR-18 @ 27 MHz), Verilog-2001
// Description:
//   Deterministic fixed-point signal generator with configurable thresholds,
//   invalid-feature gating, and explicit holding-horizon expiry.
//   Direction encoding: 2'b00 = HOLD, 2'b01 = BUY, 2'b10 = SELL
// =============================================================================

module signal_generator (
    input  wire               clk,
    input  wire               rst,                  // Synchronous active-high reset
    input  wire               enable,
    input  wire               feature_valid,
    input  wire signed [15:0] model_prediction,     // Signed Q8.8 (bps)
    input  wire        [15:0] signal_confidence,    // Unsigned Q8.8
    input  wire signed [15:0] entry_threshold,      // Positive signed Q8.8
    input  wire        [15:0] min_confidence,       // Unsigned Q8.8
    input  wire        [15:0] holding_horizon,      // Cycles to hold active signal
    output reg          [1:0] signal_direction,
    output reg                signal_valid,
    output reg                signal_expiry,
    output reg         [15:0] signal_confidence_out
);

    localparam [1:0] DIR_HOLD = 2'b00;
    localparam [1:0] DIR_BUY  = 2'b01;
    localparam [1:0] DIR_SELL = 2'b10;

    reg [15:0] horizon_counter;

    // 17-bit signed threshold comparison prevents -32768 negation overflow
    wire signed [16:0] pred_ext    = {model_prediction[15], model_prediction};
    wire signed [16:0] thresh_pos  = {entry_threshold[15], entry_threshold};
    wire signed [16:0] thresh_neg  = -thresh_pos;
    wire               conf_ok     = (signal_confidence >= min_confidence);
    wire               thresh_ok   = (entry_threshold >= 16'sd0) && (holding_horizon > 16'd0);
    wire               buy_cond    = thresh_ok && conf_ok && (pred_ext > thresh_pos);
    wire               sell_cond   = thresh_ok && conf_ok && (pred_ext < thresh_neg);

    always @(posedge clk) begin
        if (rst) begin
            signal_direction      <= DIR_HOLD;
            signal_valid          <= 1'b0;
            signal_expiry         <= 1'b0;
            signal_confidence_out <= 16'd0;
            horizon_counter       <= 16'd0;
        end else if (!enable || !feature_valid) begin
            signal_direction      <= DIR_HOLD;
            signal_valid          <= 1'b0;
            signal_expiry         <= 1'b0;
            signal_confidence_out <= 16'd0;
            horizon_counter       <= 16'd0;
        end else if (horizon_counter > 16'd1) begin
            horizon_counter <= horizon_counter - 16'd1;
            signal_valid    <= 1'b1;
            signal_expiry   <= 1'b0;
        end else if (horizon_counter == 16'd1) begin
            horizon_counter       <= 16'd0;
            signal_direction      <= DIR_HOLD;
            signal_valid          <= 1'b0;
            signal_expiry         <= 1'b1;
            signal_confidence_out <= 16'd0;
        end else begin
            signal_expiry <= 1'b0;
            if (buy_cond) begin
                signal_direction      <= DIR_BUY;
                signal_valid          <= 1'b1;
                signal_confidence_out <= signal_confidence;
                horizon_counter       <= holding_horizon;
            end else if (sell_cond) begin
                signal_direction      <= DIR_SELL;
                signal_valid          <= 1'b1;
                signal_confidence_out <= signal_confidence;
                horizon_counter       <= holding_horizon;
            end else begin
                signal_direction      <= DIR_HOLD;
                signal_valid          <= 1'b0;
                signal_confidence_out <= 16'd0;
            end
        end
    end

endmodule
