`timescale 1ns / 1ps

// =============================================================================
// Module: obi_calculator
// Description:
//   20-stage pipelined Five-Level Order Book Imbalance (OBI) calculator.
//   Computes:
//     OBI = (sum(bid_qty_0..4) - sum(ask_qty_0..4)) /
//           (sum(bid_qty_0..4) + sum(ask_qty_0..4))
//
// Arithmetic & Fixed-Point Specification:
//   - Inputs       : 10 x 32-bit unsigned quantities (bid_qty_0..4, ask_qty_0..4)
//   - Accumulators : 35-bit unsigned (max 5 * (2^32 - 1) = 21,474,836,475 < 2^35)
//   - Denominator  : 36-bit unsigned (max 10 * (2^32 - 1) = 42,949,672,950 < 2^36)
//   - Divider      : 17-stage fractional restoring divider (1 int + 16 frac bits)
//   - Rounding     : Round-half-away-from-zero using final remainder (2*rem >= denom)
//   - Output       : 18-bit signed Q2.16 (1 sign, 1 integer, 16 fractional bits)
//                    +1.0 -> 18'sd65536 (18'h10000)
//                    -1.0 -> -18'sd65536 (18'h30000)
//   - Latency      : 20 clock cycles (Stage 1..20)
//   - Throughput   : 1 result per clock cycle
// =============================================================================

module obi_calculator (
    input  wire               clk,
    input  wire               rst,          // Synchronous active-high reset
    input  wire               valid_in,
    input  wire        [31:0] bid_qty_0,
    input  wire        [31:0] bid_qty_1,
    input  wire        [31:0] bid_qty_2,
    input  wire        [31:0] bid_qty_3,
    input  wire        [31:0] bid_qty_4,
    input  wire        [31:0] ask_qty_0,
    input  wire        [31:0] ask_qty_1,
    input  wire        [31:0] ask_qty_2,
    input  wire        [31:0] ask_qty_3,
    input  wire        [31:0] ask_qty_4,
    output reg  signed [17:0] obi_out,      // Signed Q2.16
    output reg                valid_out,
    output reg                zero_vol_err
);

    // -------------------------------------------------------------------------
    // Stage 1: Bid and Ask 5-Level Summation (35-bit unsigned accumulators)
    // -------------------------------------------------------------------------
    reg        v_s1;
    reg [34:0] bid_total_s1;
    reg [34:0] ask_total_s1;

    always @(posedge clk) begin
        if (rst) begin
            v_s1         <= 1'b0;
            bid_total_s1 <= 35'd0;
            ask_total_s1 <= 35'd0;
        end else begin
            v_s1 <= valid_in;
            if (valid_in) begin
                bid_total_s1 <= {3'b000, bid_qty_0} + {3'b000, bid_qty_1} +
                                {3'b000, bid_qty_2} + {3'b000, bid_qty_3} +
                                {3'b000, bid_qty_4};
                ask_total_s1 <= {3'b000, ask_qty_0} + {3'b000, ask_qty_1} +
                                {3'b000, ask_qty_2} + {3'b000, ask_qty_3} +
                                {3'b000, ask_qty_4};
            end else begin
                bid_total_s1 <= 35'd0;
                ask_total_s1 <= 35'd0;
            end
        end
    end

    // -------------------------------------------------------------------------
    // Stage 2: Difference, Sign, Denominator, and Divider Initialization
    // -------------------------------------------------------------------------
    reg        v_s2;
    reg        zero_vol_s2;
    reg        sign_s2;
    reg [35:0] denom_s2;
    reg [35:0] rem_s2;

    wire [35:0] denom_comb_s2 = {1'b0, bid_total_s1} + {1'b0, ask_total_s1};

    always @(posedge clk) begin
        if (rst) begin
            v_s2        <= 1'b0;
            zero_vol_s2 <= 1'b0;
            sign_s2     <= 1'b0;
            denom_s2    <= 36'd0;
            rem_s2      <= 36'd0;
        end else begin
            v_s2 <= v_s1;
            if (v_s1) begin
                denom_s2    <= denom_comb_s2;
                zero_vol_s2 <= (denom_comb_s2 == 36'd0);
                if (bid_total_s1 >= ask_total_s1) begin
                    sign_s2 <= 1'b0;
                    rem_s2  <= {1'b0, (bid_total_s1 - ask_total_s1)};
                end else begin
                    sign_s2 <= 1'b1;
                    rem_s2  <= {1'b0, (ask_total_s1 - bid_total_s1)};
                end
            end else begin
                zero_vol_s2 <= 1'b0;
                sign_s2     <= 1'b0;
                denom_s2    <= 36'd0;
                rem_s2      <= 36'd0;
            end
        end
    end

    // -------------------------------------------------------------------------
    // Stages 3..19: 17-Stage Fractional Restoring Divider
    //   Stage index d = 0 (Pipeline Stage 3) computes integer bit q[16].
    //   Stage index d = 1..16 (Pipeline Stages 4..19) compute q[15]..q[0].
    // -------------------------------------------------------------------------
    reg        div_v        [0:16];
    reg        div_zero_vol [0:16];
    reg        div_sign     [0:16];
    reg [35:0] div_denom    [0:16];
    reg [35:0] div_rem      [0:16];
    reg [16:0] div_quot     [0:16];

    // Stage 3 (d = 0): Integer bit (tests rem_s2 >= denom_s2 without shift)
    always @(posedge clk) begin
        if (rst) begin
            div_v[0]        <= 1'b0;
            div_zero_vol[0] <= 1'b0;
            div_sign[0]     <= 1'b0;
            div_denom[0]    <= 36'd0;
            div_rem[0]      <= 36'd0;
            div_quot[0]     <= 17'd0;
        end else begin
            div_v[0]        <= v_s2;
            div_zero_vol[0] <= zero_vol_s2;
            div_sign[0]     <= sign_s2;
            div_denom[0]    <= denom_s2;
            if (v_s2 && !zero_vol_s2 && (rem_s2 >= denom_s2)) begin
                div_rem[0]  <= rem_s2 - denom_s2;
                div_quot[0] <= 17'd1;
            end else begin
                div_rem[0]  <= rem_s2;
                div_quot[0] <= 17'd0;
            end
        end
    end

    // Stages 4..19 (d = 1..16): 16 Fractional bits (2^-1 down to 2^-16)
    genvar d;
    generate
        for (d = 1; d <= 16; d = d + 1) begin : gen_div_stage
            wire [36:0] shifted_rem = {div_rem[d-1], 1'b0};
            wire [36:0] denom_ext   = {1'b0, div_denom[d-1]};
            wire        ge_flag     = (shifted_rem >= denom_ext);
            wire [36:0] diff_rem    = shifted_rem - denom_ext;

            always @(posedge clk) begin
                if (rst) begin
                    div_v[d]        <= 1'b0;
                    div_zero_vol[d] <= 1'b0;
                    div_sign[d]     <= 1'b0;
                    div_denom[d]    <= 36'd0;
                    div_rem[d]      <= 36'd0;
                    div_quot[d]     <= 17'd0;
                end else begin
                    div_v[d]        <= div_v[d-1];
                    div_zero_vol[d] <= div_zero_vol[d-1];
                    div_sign[d]     <= div_sign[d-1];
                    div_denom[d]    <= div_denom[d-1];
                    if (div_v[d-1] && !div_zero_vol[d-1] && ge_flag) begin
                        div_rem[d]  <= diff_rem[35:0];
                        div_quot[d] <= {div_quot[d-1][15:0], 1'b1};
                    end else begin
                        div_rem[d]  <= shifted_rem[35:0];
                        div_quot[d] <= {div_quot[d-1][15:0], 1'b0};
                    end
                end
            end
        end
    endgenerate

    // -------------------------------------------------------------------------
    // Stage 20: Round-Half-Away-From-Zero, Sign Application, Output Validation
    // -------------------------------------------------------------------------
    wire [36:0] rem_twice_s20   = {div_rem[16], 1'b0};
    wire [36:0] denom_ext_s20   = {1'b0, div_denom[16]};
    wire        round_up_s20    = (rem_twice_s20 >= denom_ext_s20);
    wire [17:0] mag_raw_s20     = {1'b0, div_quot[16]} + (round_up_s20 ? 18'd1 : 18'd0);
    // Clamp magnitude strictly to [0, 65536] (1.0 in Q2.16)
    wire [17:0] mag_clamped_s20 = (mag_raw_s20 > 18'd65536) ? 18'd65536 : mag_raw_s20;
    wire signed [17:0] signed_obi_s20 = div_sign[16]
                                        ? -$signed(mag_clamped_s20)
                                        :  $signed(mag_clamped_s20);

    always @(posedge clk) begin
        if (rst) begin
            obi_out      <= 18'sd0;
            valid_out    <= 1'b0;
            zero_vol_err <= 1'b0;
        end else if (!div_v[16]) begin
            obi_out      <= 18'sd0;
            valid_out    <= 1'b0;
            zero_vol_err <= 1'b0;
        end else if (div_zero_vol[16]) begin
            obi_out      <= 18'sd0;
            valid_out    <= 1'b0;
            zero_vol_err <= 1'b1;
        end else begin
            obi_out      <= signed_obi_s20;
            valid_out    <= 1'b1;
            zero_vol_err <= 1'b0;
        end
    end

endmodule
