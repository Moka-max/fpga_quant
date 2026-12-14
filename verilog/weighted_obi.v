`timescale 1ns / 1ps

// =============================================================================
// Module: weighted_obi
// Description:
//   21-stage pipelined Five-Level Weighted Order Book Imbalance (WOBI) engine.
//   Computes:
//     WOBI = (sum(w_i * bid_qty_i) - sum(w_i * ask_qty_i)) /
//            (sum(w_i * bid_qty_i) + sum(w_i * ask_qty_i))
//
// Arithmetic & Fixed-Point Specification:
//   - Quantities   : 10 x 32-bit unsigned (bid_qty_0..4, ask_qty_0..4)
//   - Weights      : 5 x 8-bit unsigned (w_0..w_4, e.g. [5, 4, 3, 2, 1])
//   - Products     : 40-bit unsigned (8b x 32b)
//   - Accumulators : 43-bit unsigned (max 5 * 255 * (2^32 - 1) < 2^43)
//   - Denominator  : 44-bit unsigned (max 10 * 255 * (2^32 - 1) < 2^44)
//   - Divider      : 17-stage fractional restoring divider (1 int + 16 frac bits)
//   - Rounding     : Round-half-away-from-zero using final remainder (2*rem >= denom)
//   - Output       : 18-bit signed Q2.16 (1 sign, 1 integer, 16 fractional bits)
//   - Latency      : 21 clock cycles (Stage 1..21)
//   - Throughput   : 1 result per clock cycle
// =============================================================================

module weighted_obi (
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
    input  wire         [7:0] w_0,
    input  wire         [7:0] w_1,
    input  wire         [7:0] w_2,
    input  wire         [7:0] w_3,
    input  wire         [7:0] w_4,
    output reg  signed [17:0] wobi_out,     // Signed Q2.16
    output reg                valid_out,
    output reg                zero_vol_err
);

    // -------------------------------------------------------------------------
    // Stage 1: Weighted Products (8-bit x 32-bit -> 40-bit unsigned)
    // -------------------------------------------------------------------------
    reg        v_s1;
    reg [39:0] bp0_s1, bp1_s1, bp2_s1, bp3_s1, bp4_s1;
    reg [39:0] ap0_s1, ap1_s1, ap2_s1, ap3_s1, ap4_s1;

    always @(posedge clk) begin
        if (rst) begin
            v_s1   <= 1'b0;
            bp0_s1 <= 40'd0; bp1_s1 <= 40'd0; bp2_s1 <= 40'd0; bp3_s1 <= 40'd0; bp4_s1 <= 40'd0;
            ap0_s1 <= 40'd0; ap1_s1 <= 40'd0; ap2_s1 <= 40'd0; ap3_s1 <= 40'd0; ap4_s1 <= 40'd0;
        end else begin
            v_s1 <= valid_in;
            if (valid_in) begin
                bp0_s1 <= w_0 * bid_qty_0;
                bp1_s1 <= w_1 * bid_qty_1;
                bp2_s1 <= w_2 * bid_qty_2;
                bp3_s1 <= w_3 * bid_qty_3;
                bp4_s1 <= w_4 * bid_qty_4;
                ap0_s1 <= w_0 * ask_qty_0;
                ap1_s1 <= w_1 * ask_qty_1;
                ap2_s1 <= w_2 * ask_qty_2;
                ap3_s1 <= w_3 * ask_qty_3;
                ap4_s1 <= w_4 * ask_qty_4;
            end else begin
                bp0_s1 <= 40'd0; bp1_s1 <= 40'd0; bp2_s1 <= 40'd0; bp3_s1 <= 40'd0; bp4_s1 <= 40'd0;
                ap0_s1 <= 40'd0; ap1_s1 <= 40'd0; ap2_s1 <= 40'd0; ap3_s1 <= 40'd0; ap4_s1 <= 40'd0;
            end
        end
    end

    // -------------------------------------------------------------------------
    // Stage 2: Weighted 5-Level Summation (43-bit unsigned accumulators)
    // -------------------------------------------------------------------------
    reg        v_s2;
    reg [42:0] wbid_total_s2;
    reg [42:0] wask_total_s2;

    always @(posedge clk) begin
        if (rst) begin
            v_s2          <= 1'b0;
            wbid_total_s2 <= 43'd0;
            wask_total_s2 <= 43'd0;
        end else begin
            v_s2 <= v_s1;
            if (v_s1) begin
                wbid_total_s2 <= {3'b000, bp0_s1} + {3'b000, bp1_s1} +
                                 {3'b000, bp2_s1} + {3'b000, bp3_s1} +
                                 {3'b000, bp4_s1};
                wask_total_s2 <= {3'b000, ap0_s1} + {3'b000, ap1_s1} +
                                 {3'b000, ap2_s1} + {3'b000, ap3_s1} +
                                 {3'b000, ap4_s1};
            end else begin
                wbid_total_s2 <= 43'd0;
                wask_total_s2 <= 43'd0;
            end
        end
    end

    // -------------------------------------------------------------------------
    // Stage 3: Difference, Sign, Denominator, and Divider Initialization
    // -------------------------------------------------------------------------
    reg        v_s3;
    reg        zero_vol_s3;
    reg        sign_s3;
    reg [43:0] denom_s3;
    reg [43:0] rem_s3;

    wire [43:0] denom_comb_s3 = {1'b0, wbid_total_s2} + {1'b0, wask_total_s2};

    always @(posedge clk) begin
        if (rst) begin
            v_s3        <= 1'b0;
            zero_vol_s3 <= 1'b0;
            sign_s3     <= 1'b0;
            denom_s3    <= 44'd0;
            rem_s3      <= 44'd0;
        end else begin
            v_s3 <= v_s2;
            if (v_s2) begin
                denom_s3    <= denom_comb_s3;
                zero_vol_s3 <= (denom_comb_s3 == 44'd0);
                if (wbid_total_s2 >= wask_total_s2) begin
                    sign_s3 <= 1'b0;
                    rem_s3  <= {1'b0, (wbid_total_s2 - wask_total_s2)};
                end else begin
                    sign_s3 <= 1'b1;
                    rem_s3  <= {1'b0, (wask_total_s2 - wbid_total_s2)};
                end
            end else begin
                zero_vol_s3 <= 1'b0;
                sign_s3     <= 1'b0;
                denom_s3    <= 44'd0;
                rem_s3      <= 44'd0;
            end
        end
    end

    // -------------------------------------------------------------------------
    // Stages 4..20: 17-Stage Fractional Restoring Divider (1 int + 16 frac)
    // -------------------------------------------------------------------------
    reg        div_v        [0:16];
    reg        div_zero_vol [0:16];
    reg        div_sign     [0:16];
    reg [43:0] div_denom    [0:16];
    reg [43:0] div_rem      [0:16];
    reg [16:0] div_quot     [0:16];

    // Stage 4 (d = 0): Integer bit (q[16])
    always @(posedge clk) begin
        if (rst) begin
            div_v[0]        <= 1'b0;
            div_zero_vol[0] <= 1'b0;
            div_sign[0]     <= 1'b0;
            div_denom[0]    <= 44'd0;
            div_rem[0]      <= 44'd0;
            div_quot[0]     <= 17'd0;
        end else begin
            div_v[0]        <= v_s3;
            div_zero_vol[0] <= zero_vol_s3;
            div_sign[0]     <= sign_s3;
            div_denom[0]    <= denom_s3;
            if (v_s3 && !zero_vol_s3 && (rem_s3 >= denom_s3)) begin
                div_rem[0]  <= rem_s3 - denom_s3;
                div_quot[0] <= 17'd1;
            end else begin
                div_rem[0]  <= rem_s3;
                div_quot[0] <= 17'd0;
            end
        end
    end

    // Stages 5..20 (d = 1..16): 16 Fractional bits
    genvar d;
    generate
        for (d = 1; d <= 16; d = d + 1) begin : gen_wdiv_stage
            wire [44:0] shifted_rem = {div_rem[d-1], 1'b0};
            wire [44:0] denom_ext   = {1'b0, div_denom[d-1]};
            wire        ge_flag     = (shifted_rem >= denom_ext);
            wire [44:0] diff_rem    = shifted_rem - denom_ext;

            always @(posedge clk) begin
                if (rst) begin
                    div_v[d]        <= 1'b0;
                    div_zero_vol[d] <= 1'b0;
                    div_sign[d]     <= 1'b0;
                    div_denom[d]    <= 44'd0;
                    div_rem[d]      <= 44'd0;
                    div_quot[d]     <= 17'd0;
                end else begin
                    div_v[d]        <= div_v[d-1];
                    div_zero_vol[d] <= div_zero_vol[d-1];
                    div_sign[d]     <= div_sign[d-1];
                    div_denom[d]    <= div_denom[d-1];
                    if (div_v[d-1] && !div_zero_vol[d-1] && ge_flag) begin
                        div_rem[d]  <= diff_rem[43:0];
                        div_quot[d] <= {div_quot[d-1][15:0], 1'b1};
                    end else begin
                        div_rem[d]  <= shifted_rem[43:0];
                        div_quot[d] <= {div_quot[d-1][15:0], 1'b0};
                    end
                end
            end
        end
    endgenerate

    // -------------------------------------------------------------------------
    // Stage 21: Round-Half-Away-From-Zero, Sign Application, Output Validation
    // -------------------------------------------------------------------------
    wire [44:0] rem_twice_s21   = {div_rem[16], 1'b0};
    wire [44:0] denom_ext_s21   = {1'b0, div_denom[16]};
    wire        round_up_s21    = (rem_twice_s21 >= denom_ext_s21);
    wire [17:0] mag_raw_s21     = {1'b0, div_quot[16]} + (round_up_s21 ? 18'd1 : 18'd0);
    wire [17:0] mag_clamped_s21 = (mag_raw_s21 > 18'd65536) ? 18'd65536 : mag_raw_s21;
    wire signed [17:0] signed_wobi_s21 = div_sign[16]
                                         ? -$signed(mag_clamped_s21)
                                         :  $signed(mag_clamped_s21);

    always @(posedge clk) begin
        if (rst) begin
            wobi_out     <= 18'sd0;
            valid_out    <= 1'b0;
            zero_vol_err <= 1'b0;
        end else if (!div_v[16]) begin
            wobi_out     <= 18'sd0;
            valid_out    <= 1'b0;
            zero_vol_err <= 1'b0;
        end else if (div_zero_vol[16]) begin
            wobi_out     <= 18'sd0;
            valid_out    <= 1'b0;
            zero_vol_err <= 1'b1;
        end else begin
            wobi_out     <= signed_wobi_s21;
            valid_out    <= 1'b1;
            zero_vol_err <= 1'b0;
        end
    end

endmodule
