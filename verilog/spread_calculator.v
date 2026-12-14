`timescale 1ns / 1ps

// =============================================================================
// Module: spread_calculator
// Description:
//   1-cycle pipelined Bid-Ask Spread calculator.
//   Computes:
//     Spread = signed(ask_price_0) - signed(bid_price_0)
//
// Arithmetic & Validation Specification:
//   - Inputs           : 32-bit unsigned fixed-point prices (e.g. Q24.8 or paise)
//   - Output           : 33-bit signed spread_out (handles negative/crossed books)
//   - Invalid Checks   : zero_price (bid==0 || ask==0) or crossed (bid >= ask)
//                        -> valid_out=0, invalid_err=1 (spread_out still reflects ask-bid)
//   - Latency          : 1 clock cycle
//   - Throughput       : 1 result per clock cycle
// =============================================================================

module spread_calculator (
    input  wire               clk,
    input  wire               rst,          // Synchronous active-high reset
    input  wire               valid_in,
    input  wire        [31:0] bid_price_0,
    input  wire        [31:0] ask_price_0,
    output reg  signed [32:0] spread_out,
    output reg                valid_out,
    output reg                invalid_err
);

    wire               is_zero_price = (bid_price_0 == 32'd0) || (ask_price_0 == 32'd0);
    wire               is_crossed    = (bid_price_0 >= ask_price_0);
    wire               is_invalid    = is_zero_price || is_crossed;
    wire signed [32:0] signed_diff   = $signed({1'b0, ask_price_0}) - $signed({1'b0, bid_price_0});

    always @(posedge clk) begin
        if (rst) begin
            spread_out  <= 33'sd0;
            valid_out   <= 1'b0;
            invalid_err <= 1'b0;
        end else if (!valid_in) begin
            spread_out  <= 33'sd0;
            valid_out   <= 1'b0;
            invalid_err <= 1'b0;
        end else if (is_invalid) begin
            spread_out  <= is_zero_price ? 33'sd0 : signed_diff;
            valid_out   <= 1'b0;
            invalid_err <= 1'b1;
        end else begin
            spread_out  <= signed_diff;
            valid_out   <= 1'b1;
            invalid_err <= 1'b0;
        end
    end

endmodule
