`timescale 1ns / 1ps

// =============================================================================
// Testbench: tb_feature_engine
// Description:
//   End-to-end integration testbench for feature_engine (35-cycle latency).
//   Verifies cycle-by-cycle synchronization across all 6 calculators,
//   back-to-back streaming, invalid cycles, zero-volume, crossed/locked books,
//   momentum warmup, mid-pipeline reset, max 32-bit values, and Python vectors.
// =============================================================================

module tb_feature_engine;

    localparam CLK_PERIOD    = 10;
    localparam TOTAL_LATENCY = 35;
    localparam MAX_STEPS     = 256;

    reg                clk, rst, valid_in;
    reg         [31:0] bid_price_0, ask_price_0;
    reg         [31:0] bid_qty_0, bid_qty_1, bid_qty_2, bid_qty_3, bid_qty_4;
    reg         [31:0] ask_qty_0, ask_qty_1, ask_qty_2, ask_qty_3, ask_qty_4;
    reg          [7:0] w_0, w_1, w_2, w_3, w_4;
    reg          [6:0] window_k;

    wire               feature_valid;
    wire signed [17:0] obi_out;
    wire               obi_valid, obi_zero_vol_err;
    wire signed [17:0] wobi_out;
    wire               wobi_valid, wobi_zero_vol_err;
    wire        [31:0] mid_price_out;
    wire               mid_valid, mid_invalid_err;
    wire signed [32:0] spread_out;
    wire               spread_valid, spread_invalid_err;
    wire        [31:0] microprice_out;
    wire               microprice_valid, microprice_invalid_err;
    wire signed [32:0] momentum_out;
    wire               momentum_valid, momentum_warmup_pending, momentum_window_err;

    integer pass_count, fail_count;
    integer vec_fd, scan_rc, num_steps, t;

    // Expected queues for continuous back-to-back streaming check
    reg               exp_fv   [0:MAX_STEPS-1];
    reg signed [17:0] exp_obi  [0:MAX_STEPS-1];
    reg               exp_ov   [0:MAX_STEPS-1];
    reg               exp_oe   [0:MAX_STEPS-1];
    reg signed [17:0] exp_wobi [0:MAX_STEPS-1];
    reg               exp_wv   [0:MAX_STEPS-1];
    reg               exp_we   [0:MAX_STEPS-1];
    reg        [31:0] exp_mid  [0:MAX_STEPS-1];
    reg               exp_mv   [0:MAX_STEPS-1];
    reg               exp_me   [0:MAX_STEPS-1];
    reg signed [32:0] exp_sp   [0:MAX_STEPS-1];
    reg               exp_sv   [0:MAX_STEPS-1];
    reg               exp_se   [0:MAX_STEPS-1];
    reg        [31:0] exp_mp   [0:MAX_STEPS-1];
    reg               exp_mpv  [0:MAX_STEPS-1];
    reg               exp_mpe  [0:MAX_STEPS-1];
    reg signed [32:0] exp_mom  [0:MAX_STEPS-1];
    reg               exp_momv [0:MAX_STEPS-1];
    reg               exp_momw [0:MAX_STEPS-1];
    reg               exp_mome [0:MAX_STEPS-1];

    // Input vector arrays
    reg        in_v  [0:MAX_STEPS-1];
    reg [31:0] in_bp [0:MAX_STEPS-1], in_ap [0:MAX_STEPS-1];
    reg [31:0] in_b0 [0:MAX_STEPS-1], in_b1 [0:MAX_STEPS-1], in_b2 [0:MAX_STEPS-1], in_b3 [0:MAX_STEPS-1], in_b4 [0:MAX_STEPS-1];
    reg [31:0] in_a0 [0:MAX_STEPS-1], in_a1 [0:MAX_STEPS-1], in_a2 [0:MAX_STEPS-1], in_a3 [0:MAX_STEPS-1], in_a4 [0:MAX_STEPS-1];
    reg  [7:0] in_w0 [0:MAX_STEPS-1], in_w1 [0:MAX_STEPS-1], in_w2 [0:MAX_STEPS-1], in_w3 [0:MAX_STEPS-1], in_w4 [0:MAX_STEPS-1];
    reg  [6:0] in_k  [0:MAX_STEPS-1];

    feature_engine #(.MAX_WINDOW(64)) dut (
        .clk                     (clk),
        .rst                     (rst),
        .valid_in                (valid_in),
        .bid_price_0             (bid_price_0),
        .ask_price_0             (ask_price_0),
        .bid_qty_0               (bid_qty_0),
        .bid_qty_1               (bid_qty_1),
        .bid_qty_2               (bid_qty_2),
        .bid_qty_3               (bid_qty_3),
        .bid_qty_4               (bid_qty_4),
        .ask_qty_0               (ask_qty_0),
        .ask_qty_1               (ask_qty_1),
        .ask_qty_2               (ask_qty_2),
        .ask_qty_3               (ask_qty_3),
        .ask_qty_4               (ask_qty_4),
        .w_0                     (w_0),
        .w_1                     (w_1),
        .w_2                     (w_2),
        .w_3                     (w_3),
        .w_4                     (w_4),
        .window_k                (window_k),
        .feature_valid           (feature_valid),
        .obi_out                 (obi_out),
        .obi_valid               (obi_valid),
        .obi_zero_vol_err        (obi_zero_vol_err),
        .wobi_out                (wobi_out),
        .wobi_valid              (wobi_valid),
        .wobi_zero_vol_err       (wobi_zero_vol_err),
        .mid_price_out           (mid_price_out),
        .mid_valid               (mid_valid),
        .mid_invalid_err         (mid_invalid_err),
        .spread_out              (spread_out),
        .spread_valid            (spread_valid),
        .spread_invalid_err      (spread_invalid_err),
        .microprice_out          (microprice_out),
        .microprice_valid        (microprice_valid),
        .microprice_invalid_err  (microprice_invalid_err),
        .momentum_out            (momentum_out),
        .momentum_valid          (momentum_valid),
        .momentum_warmup_pending (momentum_warmup_pending),
        .momentum_window_err     (momentum_window_err)
    );

    initial clk = 1'b0;
    always #(CLK_PERIOD / 2) clk = ~clk;

    task clear_inputs;
        begin
            valid_in    = 1'b0;
            bid_price_0 = 32'd0; ask_price_0 = 32'd0;
            bid_qty_0   = 32'd0; bid_qty_1 = 32'd0; bid_qty_2 = 32'd0; bid_qty_3 = 32'd0; bid_qty_4 = 32'd0;
            ask_qty_0   = 32'd0; ask_qty_1 = 32'd0; ask_qty_2 = 32'd0; ask_qty_3 = 32'd0; ask_qty_4 = 32'd0;
            w_0 = 8'd5; w_1 = 8'd4; w_2 = 8'd3; w_3 = 8'd2; w_4 = 8'd1;
            window_k = 7'd3;
        end
    endtask

    initial begin
        $dumpfile("sim/feature_engine.vcd");
        $dumpvars(0, tb_feature_engine);

        pass_count = 0; fail_count = 0;
        rst = 1'b1; clear_inputs;
        repeat (4) @(negedge clk);
        rst = 1'b0;

        // ---------------------------------------------------------------------
        // 1. Load & Stream Continuous Python Vectors (back-to-back + edge cases)
        // ---------------------------------------------------------------------
        vec_fd = $fopen("sim/feature_engine_vectors.txt", "r");
        if (vec_fd == 0) begin
            $display("[FAIL] Could not open sim/feature_engine_vectors.txt");
            $finish_and_return(1);
        end

        num_steps = 0;
        while (!$feof(vec_fd) && num_steps < MAX_STEPS) begin
            scan_rc = $fscanf(
                vec_fd,
                "%d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d | %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d\n",
                in_v[num_steps], in_bp[num_steps], in_ap[num_steps],
                in_b0[num_steps], in_b1[num_steps], in_b2[num_steps], in_b3[num_steps], in_b4[num_steps],
                in_a0[num_steps], in_a1[num_steps], in_a2[num_steps], in_a3[num_steps], in_a4[num_steps],
                in_w0[num_steps], in_w1[num_steps], in_w2[num_steps], in_w3[num_steps], in_w4[num_steps],
                in_k[num_steps],
                exp_fv[num_steps],
                exp_obi[num_steps], exp_ov[num_steps], exp_oe[num_steps],
                exp_wobi[num_steps], exp_wv[num_steps], exp_we[num_steps],
                exp_mid[num_steps], exp_mv[num_steps], exp_me[num_steps],
                exp_sp[num_steps], exp_sv[num_steps], exp_se[num_steps],
                exp_mp[num_steps], exp_mpv[num_steps], exp_mpe[num_steps],
                exp_mom[num_steps], exp_momv[num_steps], exp_momw[num_steps], exp_mome[num_steps]
            );
            if (scan_rc == 39) begin
                num_steps = num_steps + 1;
            end
        end
        $fclose(vec_fd);
        $display("Loaded %0d continuous streaming cycles from Python reference.", num_steps);

        // Drive inputs on consecutive negedges; check outputs after TOTAL_LATENCY
        for (t = 0; t < num_steps + TOTAL_LATENCY; t = t + 1) begin
            @(negedge clk);
            if (t < num_steps) begin
                valid_in    = in_v[t];
                bid_price_0 = in_bp[t];
                ask_price_0 = in_ap[t];
                bid_qty_0   = in_b0[t]; bid_qty_1 = in_b1[t]; bid_qty_2 = in_b2[t]; bid_qty_3 = in_b3[t]; bid_qty_4 = in_b4[t];
                ask_qty_0   = in_a0[t]; ask_qty_1 = in_a1[t]; ask_qty_2 = in_a2[t]; ask_qty_3 = in_a3[t]; ask_qty_4 = in_a4[t];
                w_0 = in_w0[t]; w_1 = in_w1[t]; w_2 = in_w2[t]; w_3 = in_w3[t]; w_4 = in_w4[t];
                window_k    = in_k[t];
            end else begin
                clear_inputs;
            end

            // At t >= TOTAL_LATENCY, outputs correspond to snapshot (t - TOTAL_LATENCY)
            if (t >= TOTAL_LATENCY) begin : chk
                integer s;
                s = t - TOTAL_LATENCY;
                if (feature_valid           === exp_fv[s]   &&
                    obi_out                 === exp_obi[s]  &&
                    obi_valid               === exp_ov[s]   &&
                    obi_zero_vol_err        === exp_oe[s]   &&
                    wobi_out                === exp_wobi[s] &&
                    wobi_valid              === exp_wv[s]   &&
                    wobi_zero_vol_err       === exp_we[s]   &&
                    mid_price_out           === exp_mid[s]  &&
                    mid_valid               === exp_mv[s]   &&
                    mid_invalid_err         === exp_me[s]   &&
                    spread_out              === exp_sp[s]   &&
                    spread_valid            === exp_sv[s]   &&
                    spread_invalid_err      === exp_se[s]   &&
                    microprice_out          === exp_mp[s]   &&
                    microprice_valid        === exp_mpv[s]  &&
                    microprice_invalid_err  === exp_mpe[s]  &&
                    momentum_out            === exp_mom[s]  &&
                    momentum_valid          === exp_momv[s] &&
                    momentum_warmup_pending === exp_momw[s] &&
                    momentum_window_err     === exp_mome[s]) begin
                    pass_count = pass_count + 1;
                end else begin
                    fail_count = fail_count + 1;
                    $display("[FAIL] Snapshot s=%0d", s);
                    $display("  fv=%b(%b) obi=%0d(%0d) ov=%b(%b) oe=%b(%b)",
                             feature_valid, exp_fv[s], obi_out, exp_obi[s], obi_valid, exp_ov[s], obi_zero_vol_err, exp_oe[s]);
                    $display("  wobi=%0d(%0d) wv=%b(%b) we=%b(%b) mid=%0d(%0d) mv=%b(%b) me=%b(%b)",
                             wobi_out, exp_wobi[s], wobi_valid, exp_wv[s], wobi_zero_vol_err, exp_we[s],
                             mid_price_out, exp_mid[s], mid_valid, exp_mv[s], mid_invalid_err, exp_me[s]);
                    $display("  sp=%0d(%0d) sv=%b(%b) se=%b(%b) mp=%0d(%0d) mpv=%b(%b) mpe=%b(%b)",
                             spread_out, exp_sp[s], spread_valid, exp_sv[s], spread_invalid_err, exp_se[s],
                             microprice_out, exp_mp[s], microprice_valid, exp_mpv[s], microprice_invalid_err, exp_mpe[s]);
                    $display("  mom=%0d(%0d) momv=%b(%b) momw=%b(%b) mome=%b(%b)",
                             momentum_out, exp_mom[s], momentum_valid, exp_momv[s],
                             momentum_warmup_pending, exp_momw[s], momentum_window_err, exp_mome[s]);
                end
            end
        end

        // ---------------------------------------------------------------------
        // 2. Mid-Pipeline Synchronous Reset Test
        // ---------------------------------------------------------------------
        @(negedge clk);
        valid_in = 1'b1; bid_price_0 = 32'd10000; ask_price_0 = 32'd10200;
        bid_qty_0 = 32'd900; ask_qty_0 = 32'd100; window_k = 7'd1;
        @(negedge clk);
        clear_inputs;
        repeat (10) @(negedge clk);
        rst = 1'b1;
        @(negedge clk);
        rst = 1'b0;
        repeat (TOTAL_LATENCY) @(negedge clk);
        if (feature_valid === 1'b0 && obi_valid === 1'b0 && wobi_valid === 1'b0 &&
            mid_valid === 1'b0 && spread_valid === 1'b0 && microprice_valid === 1'b0 &&
            momentum_valid === 1'b0) begin
            pass_count = pass_count + 1;
            $display("[PASS] Mid_Pipeline_Reset");
        end else begin
            fail_count = fail_count + 1;
            $display("[FAIL] Mid_Pipeline_Reset");
        end

        $display("============================================================");
        $display("FEATURE ENGINE TEST SUMMARY: %0d PASSED, %0d FAILED", pass_count, fail_count);
        $display("============================================================");
        if (fail_count != 0) $finish_and_return(1);
        $finish;
    end

endmodule
