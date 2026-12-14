`timescale 1ns / 1ps

// =============================================================================
// Module: feature_engine
// Description:
//   Unified, pipeline-aligned Five-Level Market Microstructure Feature Engine.
//   Integrates all 6 verified calculators without modifying any submodule:
//     - obi_calculator        (20 cycles -> +15 delay = 35 cycles)
//     - weighted_obi          (21 cycles -> +14 delay = 35 cycles)
//     - midprice_calculator   ( 1 cycle  -> +34 delay = 35 cycles)
//     - spread_calculator     ( 1 cycle  -> +34 delay = 35 cycles)
//     - microprice_calculator (35 cycles ->  +0 delay = 35 cycles)
//     - momentum_calculator   (1+1=2 cyc -> +33 delay = 35 cycles)
//
// Pipeline Synchronization:
//   - End-to-End Latency : 35 clock cycles
//   - Throughput         : 1 synchronized feature vector per clock cycle
//   - feature_valid      : Tracks input valid_in across 35 cycles; individual
//                          sub-feature valid/error flags are preserved per output.
// =============================================================================

module feature_engine #(
    parameter MAX_WINDOW = 64
) (
    input  wire               clk,
    input  wire               rst,            // Synchronous active-high reset
    input  wire               valid_in,
    // Level 1 (best) prices: 32-bit unsigned
    input  wire        [31:0] bid_price_0,
    input  wire        [31:0] ask_price_0,
    // 5-level bid/ask quantities: 32-bit unsigned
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
    // Configurable WOBI weights (8-bit unsigned) & Momentum window (1..MAX_WINDOW)
    input  wire         [7:0] w_0,
    input  wire         [7:0] w_1,
    input  wire         [7:0] w_2,
    input  wire         [7:0] w_3,
    input  wire         [7:0] w_4,
    input  wire         [6:0] window_k,

    // Synchronized Feature Vector Outputs (all aligned to cycle T+35)
    output wire               feature_valid,
    output wire signed [17:0] obi_out,
    output wire               obi_valid,
    output wire               obi_zero_vol_err,
    output wire signed [17:0] wobi_out,
    output wire               wobi_valid,
    output wire               wobi_zero_vol_err,
    output wire        [31:0] mid_price_out,
    output wire               mid_valid,
    output wire               mid_invalid_err,
    output wire signed [32:0] spread_out,
    output wire               spread_valid,
    output wire               spread_invalid_err,
    output wire        [31:0] microprice_out,
    output wire               microprice_valid,
    output wire               microprice_invalid_err,
    output wire signed [32:0] momentum_out,
    output wire               momentum_valid,
    output wire               momentum_warmup_pending,
    output wire               momentum_window_err
);

    localparam TOTAL_LATENCY    = 35;
    localparam OBI_DELAY        = 15; // 35 - 20
    localparam WOBI_DELAY       = 14; // 35 - 21
    localparam MID_SPREAD_DELAY = 34; // 35 - 1
    localparam MOM_DELAY        = 33; // 35 - 2

    // -------------------------------------------------------------------------
    // 1. Submodule Instantiations
    // -------------------------------------------------------------------------
    wire signed [17:0] obi_raw;
    wire               obi_v_raw, obi_err_raw;

    obi_calculator u_obi (
        .clk          (clk),
        .rst          (rst),
        .valid_in     (valid_in),
        .bid_qty_0    (bid_qty_0),
        .bid_qty_1    (bid_qty_1),
        .bid_qty_2    (bid_qty_2),
        .bid_qty_3    (bid_qty_3),
        .bid_qty_4    (bid_qty_4),
        .ask_qty_0    (ask_qty_0),
        .ask_qty_1    (ask_qty_1),
        .ask_qty_2    (ask_qty_2),
        .ask_qty_3    (ask_qty_3),
        .ask_qty_4    (ask_qty_4),
        .obi_out      (obi_raw),
        .valid_out    (obi_v_raw),
        .zero_vol_err (obi_err_raw)
    );

    wire signed [17:0] wobi_raw;
    wire               wobi_v_raw, wobi_err_raw;

    weighted_obi u_wobi (
        .clk          (clk),
        .rst          (rst),
        .valid_in     (valid_in),
        .bid_qty_0    (bid_qty_0),
        .bid_qty_1    (bid_qty_1),
        .bid_qty_2    (bid_qty_2),
        .bid_qty_3    (bid_qty_3),
        .bid_qty_4    (bid_qty_4),
        .ask_qty_0    (ask_qty_0),
        .ask_qty_1    (ask_qty_1),
        .ask_qty_2    (ask_qty_2),
        .ask_qty_3    (ask_qty_3),
        .ask_qty_4    (ask_qty_4),
        .w_0          (w_0),
        .w_1          (w_1),
        .w_2          (w_2),
        .w_3          (w_3),
        .w_4          (w_4),
        .wobi_out     (wobi_raw),
        .valid_out    (wobi_v_raw),
        .zero_vol_err (wobi_err_raw)
    );

    wire [31:0] mid_raw;
    wire        mid_v_raw, mid_err_raw;

    midprice_calculator u_midprice (
        .clk           (clk),
        .rst           (rst),
        .valid_in      (valid_in),
        .bid_price_0   (bid_price_0),
        .ask_price_0   (ask_price_0),
        .mid_price_out (mid_raw),
        .valid_out     (mid_v_raw),
        .invalid_err   (mid_err_raw)
    );

    wire signed [32:0] spread_raw;
    wire               spread_v_raw, spread_err_raw;

    spread_calculator u_spread (
        .clk         (clk),
        .rst         (rst),
        .valid_in    (valid_in),
        .bid_price_0 (bid_price_0),
        .ask_price_0 (ask_price_0),
        .spread_out  (spread_raw),
        .valid_out   (spread_v_raw),
        .invalid_err (spread_err_raw)
    );

    // Microprice sets the critical pipeline depth (35 cycles, 0 extra delay)
    microprice_calculator u_microprice (
        .clk            (clk),
        .rst            (rst),
        .valid_in       (valid_in),
        .bid_price_0    (bid_price_0),
        .ask_price_0    (ask_price_0),
        .bid_qty_0      (bid_qty_0),
        .ask_qty_0      (ask_qty_0),
        .microprice_out (microprice_out),
        .valid_out      (microprice_valid),
        .invalid_err    (microprice_invalid_err)
    );

    // Delay window_k by 1 cycle to align with midprice_calculator output
    reg [6:0] window_k_d1;
    always @(posedge clk) begin
        if (rst) window_k_d1 <= 7'd0;
        else     window_k_d1 <= window_k;
    end

    wire signed [32:0] mom_raw;
    wire               mom_v_raw, mom_wp_raw, mom_we_raw;

    momentum_calculator #(.MAX_WINDOW(MAX_WINDOW)) u_momentum (
        .clk            (clk),
        .rst            (rst),
        .valid_in       (mid_v_raw),
        .price_in       (mid_raw),
        .window_k       (window_k_d1),
        .momentum_out   (mom_raw),
        .valid_out      (mom_v_raw),
        .warmup_pending (mom_wp_raw),
        .window_err     (mom_we_raw)
    );

    // -------------------------------------------------------------------------
    // 2. Snapshot-Level feature_valid Shift Register (35 cycles)
    // -------------------------------------------------------------------------
    reg [TOTAL_LATENCY-1:0] valid_pipe;
    integer idx;

    always @(posedge clk) begin
        if (rst) begin
            valid_pipe <= {TOTAL_LATENCY{1'b0}};
        end else begin
            valid_pipe <= {valid_pipe[TOTAL_LATENCY-2:0], valid_in};
        end
    end
    assign feature_valid = valid_pipe[TOTAL_LATENCY-1];

    // -------------------------------------------------------------------------
    // 3. OBI Delay Alignment (15 cycles)
    // -------------------------------------------------------------------------
    reg signed [17:0] obi_dly     [0:OBI_DELAY-1];
    reg               obi_v_dly   [0:OBI_DELAY-1];
    reg               obi_err_dly [0:OBI_DELAY-1];

    always @(posedge clk) begin
        if (rst) begin
            for (idx = 0; idx < OBI_DELAY; idx = idx + 1) begin
                obi_dly[idx]     <= 18'sd0;
                obi_v_dly[idx]   <= 1'b0;
                obi_err_dly[idx] <= 1'b0;
            end
        end else begin
            obi_dly[0]     <= obi_raw;
            obi_v_dly[0]   <= obi_v_raw;
            obi_err_dly[0] <= obi_err_raw;
            for (idx = 1; idx < OBI_DELAY; idx = idx + 1) begin
                obi_dly[idx]     <= obi_dly[idx-1];
                obi_v_dly[idx]   <= obi_v_dly[idx-1];
                obi_err_dly[idx] <= obi_err_dly[idx-1];
            end
        end
    end
    assign obi_out          = obi_dly[OBI_DELAY-1];
    assign obi_valid        = obi_v_dly[OBI_DELAY-1];
    assign obi_zero_vol_err = obi_err_dly[OBI_DELAY-1];

    // -------------------------------------------------------------------------
    // 4. Weighted OBI Delay Alignment (14 cycles)
    // -------------------------------------------------------------------------
    reg signed [17:0] wobi_dly     [0:WOBI_DELAY-1];
    reg               wobi_v_dly   [0:WOBI_DELAY-1];
    reg               wobi_err_dly [0:WOBI_DELAY-1];

    always @(posedge clk) begin
        if (rst) begin
            for (idx = 0; idx < WOBI_DELAY; idx = idx + 1) begin
                wobi_dly[idx]     <= 18'sd0;
                wobi_v_dly[idx]   <= 1'b0;
                wobi_err_dly[idx] <= 1'b0;
            end
        end else begin
            wobi_dly[0]     <= wobi_raw;
            wobi_v_dly[0]   <= wobi_v_raw;
            wobi_err_dly[0] <= wobi_err_raw;
            for (idx = 1; idx < WOBI_DELAY; idx = idx + 1) begin
                wobi_dly[idx]     <= wobi_dly[idx-1];
                wobi_v_dly[idx]   <= wobi_v_dly[idx-1];
                wobi_err_dly[idx] <= wobi_err_dly[idx-1];
            end
        end
    end
    assign wobi_out          = wobi_dly[WOBI_DELAY-1];
    assign wobi_valid        = wobi_v_dly[WOBI_DELAY-1];
    assign wobi_zero_vol_err = wobi_err_dly[WOBI_DELAY-1];

    // -------------------------------------------------------------------------
    // 5. Mid-Price & Spread Delay Alignment (34 cycles)
    // -------------------------------------------------------------------------
    reg        [31:0] mid_dly        [0:MID_SPREAD_DELAY-1];
    reg               mid_v_dly      [0:MID_SPREAD_DELAY-1];
    reg               mid_err_dly    [0:MID_SPREAD_DELAY-1];
    reg signed [32:0] spread_dly     [0:MID_SPREAD_DELAY-1];
    reg               spread_v_dly   [0:MID_SPREAD_DELAY-1];
    reg               spread_err_dly [0:MID_SPREAD_DELAY-1];

    always @(posedge clk) begin
        if (rst) begin
            for (idx = 0; idx < MID_SPREAD_DELAY; idx = idx + 1) begin
                mid_dly[idx]        <= 32'd0;
                mid_v_dly[idx]      <= 1'b0;
                mid_err_dly[idx]    <= 1'b0;
                spread_dly[idx]     <= 33'sd0;
                spread_v_dly[idx]   <= 1'b0;
                spread_err_dly[idx] <= 1'b0;
            end
        end else begin
            mid_dly[0]        <= mid_raw;
            mid_v_dly[0]      <= mid_v_raw;
            mid_err_dly[0]    <= mid_err_raw;
            spread_dly[0]     <= spread_raw;
            spread_v_dly[0]   <= spread_v_raw;
            spread_err_dly[0] <= spread_err_raw;
            for (idx = 1; idx < MID_SPREAD_DELAY; idx = idx + 1) begin
                mid_dly[idx]        <= mid_dly[idx-1];
                mid_v_dly[idx]      <= mid_v_dly[idx-1];
                mid_err_dly[idx]    <= mid_err_dly[idx-1];
                spread_dly[idx]     <= spread_dly[idx-1];
                spread_v_dly[idx]   <= spread_v_dly[idx-1];
                spread_err_dly[idx] <= spread_err_dly[idx-1];
            end
        end
    end
    assign mid_price_out      = mid_dly[MID_SPREAD_DELAY-1];
    assign mid_valid          = mid_v_dly[MID_SPREAD_DELAY-1];
    assign mid_invalid_err    = mid_err_dly[MID_SPREAD_DELAY-1];
    assign spread_out         = spread_dly[MID_SPREAD_DELAY-1];
    assign spread_valid       = spread_v_dly[MID_SPREAD_DELAY-1];
    assign spread_invalid_err = spread_err_dly[MID_SPREAD_DELAY-1];

    // -------------------------------------------------------------------------
    // 6. Momentum Delay Alignment (33 cycles)
    // -------------------------------------------------------------------------
    reg signed [32:0] mom_dly    [0:MOM_DELAY-1];
    reg               mom_v_dly  [0:MOM_DELAY-1];
    reg               mom_wp_dly [0:MOM_DELAY-1];
    reg               mom_we_dly [0:MOM_DELAY-1];

    always @(posedge clk) begin
        if (rst) begin
            for (idx = 0; idx < MOM_DELAY; idx = idx + 1) begin
                mom_dly[idx]    <= 33'sd0;
                mom_v_dly[idx]  <= 1'b0;
                mom_wp_dly[idx] <= 1'b0;
                mom_we_dly[idx] <= 1'b0;
            end
        end else begin
            mom_dly[0]    <= mom_raw;
            mom_v_dly[0]  <= mom_v_raw;
            mom_wp_dly[0] <= mom_wp_raw;
            mom_we_dly[0] <= mom_we_raw;
            for (idx = 1; idx < MOM_DELAY; idx = idx + 1) begin
                mom_dly[idx]    <= mom_dly[idx-1];
                mom_v_dly[idx]  <= mom_v_dly[idx-1];
                mom_wp_dly[idx] <= mom_wp_dly[idx-1];
                mom_we_dly[idx] <= mom_we_dly[idx-1];
            end
        end
    end
    assign momentum_out            = mom_dly[MOM_DELAY-1];
    assign momentum_valid          = mom_v_dly[MOM_DELAY-1];
    assign momentum_warmup_pending = mom_wp_dly[MOM_DELAY-1];
    assign momentum_window_err     = mom_we_dly[MOM_DELAY-1];

endmodule
