`timescale 1ns / 1ps

// =============================================================================
// Module: midprice_calculator
// Description:
//   1-cycle pipelined Best Bid/Ask Mid-Price calculator.
//   Computes:
//     MidPrice = round_half_up((bid_price_0 + ask_price_0) / 2)
//
// Arithmetic & Validation Specification:
//   - Inputs           : 32-bit unsigned fixed-point prices (e.g. Q24.8 or paise)
//   - Sum              : 33-bit unsigned (overflow-free for all 32-bit inputs)
//   - Output           : 32-bit unsigned mid_price_out (same fixed-point scale)
//   - Invalid Checks   : zero_price (bid==0 || ask==0) or crossed (bid >= ask)
//                        -> mid_price_out=0, valid_out=0, invalid_err=1
//   - Latency          : 1 clock cycle
//   - Throughput       : 1 result per clock cycle
// =============================================================================

module midprice_calculator (
    input  wire        clk,
    input  wire        rst,          // Synchronous active-high reset
    input  wire        valid_in,
    input  wire [31:0] bid_price_0,
    input  wire [31:0] ask_price_0,
    output reg  [31:0] mid_price_out,
    output reg         valid_out,
    output reg         invalid_err
);

    wire        is_zero_price = (bid_price_0 == 32'd0) || (ask_price_0 == 32'd0);
    wire        is_crossed    = (bid_price_0 >= ask_price_0);
    wire        is_invalid    = is_zero_price || is_crossed;
    wire [33:0] sum_plus_one  = {2'b00, bid_price_0} + {2'b00, ask_price_0} + 34'd1;

    always @(posedge clk) begin
        if (rst) begin
            mid_price_out <= 32'd0;
            valid_out     <= 1'b0;
            invalid_err   <= 1'b0;
        end else if (!valid_in) begin
            mid_price_out <= 32'd0;
            valid_out     <= 1'b0;
            invalid_err   <= 1'b0;
        end else if (is_invalid) begin
            mid_price_out <= 32'd0;
            valid_out     <= 1'b0;
            invalid_err   <= 1'b1;
        end else begin
            mid_price_out <= sum_plus_one[32:1];
            valid_out     <= 1'b1;
            invalid_err   <= 1'b0;
        end
    end

endmodule
