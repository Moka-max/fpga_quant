`timescale 1ns / 1ps

// =============================================================================
// Module: microprice_calculator
// Description:
//   35-stage pipelined Stoikov Microprice calculator.
//   Computes:
//     P_micro = (P_ask * Q_bid + P_bid * Q_ask) / (Q_bid + Q_ask)
//             = P_bid + round_half_up(((P_ask - P_bid) * Q_bid) / (Q_bid + Q_ask))
//
// Arithmetic & Validation Specification:
//   - Prices        : 32-bit unsigned fixed-point (e.g. paise or Q24.8)
//   - Quantities    : 32-bit unsigned integers (Q_bid, Q_ask)
//   - Denominator   : 33-bit unsigned (Q_bid + Q_ask)
//   - Numerator     : 64-bit unsigned ((P_ask - P_bid) * Q_bid + denom/2)
//   - Divider       : 32-stage pipelined unsigned restoring divider
//   - Output        : 32-bit unsigned microprice_out (bounded in [P_bid, P_ask])
//   - Invalid Check : zero_price || crossed/locked (bid >= ask) || zero_vol
//   - Latency       : 35 clock cycles
//   - Throughput    : 1 result per clock cycle
// =============================================================================

module microprice_calculator (
    input  wire        clk,
    input  wire        rst,          // Synchronous active-high reset
    input  wire        valid_in,
    input  wire [31:0] bid_price_0,
    input  wire [31:0] ask_price_0,
    input  wire [31:0] bid_qty_0,
    input  wire [31:0] ask_qty_0,
    output reg  [31:0] microprice_out,
    output reg         valid_out,
    output reg         invalid_err
);

    // -------------------------------------------------------------------------
    // Stage 1: Input Validation, Spread, and Denominator
    // -------------------------------------------------------------------------
    reg        v_s1;
    reg        err_s1;
    reg [31:0] bid_p_s1;
    reg [31:0] spread_s1;
    reg [31:0] bid_q_s1;
    reg [32:0] denom_s1;

    wire [32:0] denom_comb_s1 = {1'b0, bid_qty_0} + {1'b0, ask_qty_0};
    wire        inv_comb_s1   = (bid_price_0 == 32'd0) || (ask_price_0 == 32'd0) ||
                                (bid_price_0 >= ask_price_0) || (denom_comb_s1 == 33'd0);

    always @(posedge clk) begin
        if (rst) begin
            v_s1      <= 1'b0;
            err_s1    <= 1'b0;
            bid_p_s1  <= 32'd0;
            spread_s1 <= 32'd0;
            bid_q_s1  <= 32'd0;
            denom_s1  <= 33'd0;
        end else begin
            v_s1 <= valid_in;
            if (valid_in) begin
                err_s1    <= inv_comb_s1;
                bid_p_s1  <= bid_price_0;
                spread_s1 <= inv_comb_s1 ? 32'd0 : (ask_price_0 - bid_price_0);
                bid_q_s1  <= bid_qty_0;
                denom_s1  <= denom_comb_s1;
            end else begin
                err_s1    <= 1'b0;
                bid_p_s1  <= 32'd0;
                spread_s1 <= 32'd0;
                bid_q_s1  <= 32'd0;
                denom_s1  <= 33'd0;
            end
        end
    end

    // -------------------------------------------------------------------------
    // Stage 2: 32x32 Numerator + Half-Denom Rounding Bias (64-bit unsigned)
    // -------------------------------------------------------------------------
    reg        v_s2;
    reg        err_s2;
    reg [31:0] bid_p_s2;
    reg [32:0] denom_s2;
    reg [63:0] dividend_s2;

    wire [63:0] prod_s2 = spread_s1 * bid_q_s1;

    always @(posedge clk) begin
        if (rst) begin
            v_s2        <= 1'b0;
            err_s2      <= 1'b0;
            bid_p_s2    <= 32'd0;
            denom_s2    <= 33'd0;
            dividend_s2 <= 64'd0;
        end else begin
            v_s2     <= v_s1;
            err_s2   <= err_s1;
            bid_p_s2 <= bid_p_s1;
            denom_s2 <= denom_s1;
            if (v_s1 && !err_s1) begin
                dividend_s2 <= prod_s2 + {32'd0, denom_s1[32:1]};
            end else begin
                dividend_s2 <= 64'd0;
            end
        end
    end

    // -------------------------------------------------------------------------
    // Stages 3..34: 32-Stage Pipelined Unsigned Restoring Divider (64b / 33b)
    //   Note: dividend_s2 / denom_s2 <= spread_s1 < 2^32, so upper 32 bits
    //   of quotient are guaranteed 0; we shift out bits 63..32 in 32 stages
    //   starting from upper bits [63:32] down to [31:0]?
    //   Wait: standard 64-bit restoring division needs 64 steps unless we know
    //   dividend < (denom << 32), which IS TRUE here because:
    //     prod_s2 = spread * Q_bid < 2^32 * denom => dividend < 2^32 * denom.
    //   Therefore rem_init = dividend[63:32] < denom is ALWAYS true!
    //   We shift in dividend[31:0] one bit per stage over 32 stages!
    // -------------------------------------------------------------------------
    reg        div_v     [0:32];
    reg        div_err   [0:32];
    reg [31:0] div_bid_p [0:32];
    reg [32:0] div_denom [0:32];
    reg [32:0] div_rem   [0:32];
    reg [31:0] div_quot  [0:32];
    reg [31:0] div_shift [0:32];

    // Pre-stage assignment (index 0 holds Stage 2 outputs mapped for genvar)
    always @(*) begin
        div_v[0]     = v_s2;
        div_err[0]   = err_s2;
        div_bid_p[0] = bid_p_s2;
        div_denom[0] = denom_s2;
        div_rem[0]   = {1'b0, dividend_s2[63:32]};
        div_quot[0]  = 32'd0;
        div_shift[0] = dividend_s2[31:0];
    end

    genvar d;
    generate
        for (d = 1; d <= 32; d = d + 1) begin : gen_mdiv_stage
            wire [33:0] rem_next_in = {div_rem[d-1], div_shift[d-1][31]};
            wire [33:0] denom_ext   = {1'b0, div_denom[d-1]};
            wire        ge_flag     = (rem_next_in >= denom_ext);
            wire [33:0] diff_rem    = rem_next_in - denom_ext;

            always @(posedge clk) begin
                if (rst) begin
                    div_v[d]     <= 1'b0;
                    div_err[d]   <= 1'b0;
                    div_bid_p[d] <= 32'd0;
                    div_denom[d] <= 33'd0;
                    div_rem[d]   <= 33'd0;
                    div_quot[d]  <= 32'd0;
                    div_shift[d] <= 32'd0;
                end else begin
                    div_v[d]     <= div_v[d-1];
                    div_err[d]   <= div_err[d-1];
                    div_bid_p[d] <= div_bid_p[d-1];
                    div_denom[d] <= div_denom[d-1];
                    div_shift[d] <= {div_shift[d-1][30:0], 1'b0};
                    if (div_v[d-1] && !div_err[d-1] && ge_flag) begin
                        div_rem[d]  <= diff_rem[32:0];
                        div_quot[d] <= {div_quot[d-1][30:0], 1'b1};
                    end else begin
                        div_rem[d]  <= rem_next_in[32:0];
                        div_quot[d] <= {div_quot[d-1][30:0], 1'b0};
                    end
                end
            end
        end
    endgenerate

    // -------------------------------------------------------------------------
    // Stage 35: Final Addition (P_bid + offset) and Output Validation
    // -------------------------------------------------------------------------
    always @(posedge clk) begin
        if (rst) begin
            microprice_out <= 32'd0;
            valid_out      <= 1'b0;
            invalid_err    <= 1'b0;
        end else if (!div_v[32]) begin
            microprice_out <= 32'd0;
            valid_out      <= 1'b0;
            invalid_err    <= 1'b0;
        end else if (div_err[32]) begin
            microprice_out <= 32'd0;
            valid_out      <= 1'b0;
            invalid_err    <= 1'b1;
        end else begin
            microprice_out <= div_bid_p[32] + div_quot[32];
            valid_out      <= 1'b1;
            invalid_err    <= 1'b0;
        end
    end

endmodule
