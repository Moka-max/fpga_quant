`timescale 1ns / 1ps

// =============================================================================
// Testbench: tb_feature_stream
// Description:
//   Streaming Python-FPGA bridge testbench for feature_engine (Phase 4A).
//   Reads arbitrary-length snapshot streams from sim/stream_in.txt, drives
//   1 snapshot/clock into feature_engine, and writes synchronized 35-cycle-aligned
//   feature vectors to sim/stream_out.txt.
// =============================================================================

module tb_feature_stream;

    localparam CLK_PERIOD    = 10;
    localparam TOTAL_LATENCY = 35;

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

    integer in_fd, out_fd, scan_rc;
    integer cyc, total_in, flush_cyc;
    reg eof_reached;

    reg        r_vin;
    reg [31:0] r_bp, r_ap;
    reg [31:0] r_b0, r_b1, r_b2, r_b3, r_b4;
    reg [31:0] r_a0, r_a1, r_a2, r_a3, r_a4;
    reg  [7:0] r_w0, r_w1, r_w2, r_w3, r_w4;
    reg  [6:0] r_k;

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
            window_k = 7'd5;
        end
    endtask

    initial begin
        in_fd  = $fopen("sim/stream_in.txt", "r");
        out_fd = $fopen("sim/stream_out.txt", "w");
        if (in_fd == 0 || out_fd == 0) begin
            $display("[FAIL] Could not open stream_in.txt or stream_out.txt");
            $finish_and_return(1);
        end

        rst = 1'b1; clear_inputs;
        repeat (4) @(negedge clk);
        rst = 1'b0;

        cyc = 0;
        total_in = 0;
        flush_cyc = 0;
        eof_reached = 1'b0;

        while (!eof_reached || flush_cyc < TOTAL_LATENCY) begin
            @(negedge clk);
            if (!eof_reached) begin
                scan_rc = $fscanf(
                    in_fd,
                    "%d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d\n",
                    r_vin, r_bp, r_ap,
                    r_b0, r_b1, r_b2, r_b3, r_b4,
                    r_a0, r_a1, r_a2, r_a3, r_a4,
                    r_w0, r_w1, r_w2, r_w3, r_w4,
                    r_k
                );
                if (scan_rc == 19) begin
                    valid_in    = r_vin;
                    bid_price_0 = r_bp;
                    ask_price_0 = r_ap;
                    bid_qty_0   = r_b0; bid_qty_1 = r_b1; bid_qty_2 = r_b2; bid_qty_3 = r_b3; bid_qty_4 = r_b4;
                    ask_qty_0   = r_a0; ask_qty_1 = r_a1; ask_qty_2 = r_a2; ask_qty_3 = r_a3; ask_qty_4 = r_a4;
                    w_0 = r_w0; w_1 = r_w1; w_2 = r_w2; w_3 = r_w3; w_4 = r_w4;
                    window_k    = r_k;
                    total_in    = total_in + 1;
                end else begin
                    eof_reached = 1'b1;
                    clear_inputs;
                    flush_cyc = flush_cyc + 1;
                end
            end else begin
                clear_inputs;
                flush_cyc = flush_cyc + 1;
            end

            if (cyc >= TOTAL_LATENCY && (cyc - TOTAL_LATENCY) < total_in) begin
                $fwrite(
                    out_fd,
                    "%0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d\n",
                    feature_valid,
                    obi_out, obi_valid, obi_zero_vol_err,
                    wobi_out, wobi_valid, wobi_zero_vol_err,
                    mid_price_out, mid_valid, mid_invalid_err,
                    spread_out, spread_valid, spread_invalid_err,
                    microprice_out, microprice_valid, microprice_invalid_err,
                    momentum_out, momentum_valid, momentum_warmup_pending, momentum_window_err
                );
            end
            cyc = cyc + 1;
        end

        $fclose(in_fd);
        $fclose(out_fd);
        $display("[PASS] Streamed %0d snapshots through feature_engine -> sim/stream_out.txt", total_in);
        $finish;
    end

endmodule
