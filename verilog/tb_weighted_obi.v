`timescale 1ns / 1ps

// =============================================================================
// Testbench: tb_weighted_obi
// Description:
//   Independent self-checking testbench for weighted_obi (21-cycle pipeline).
// =============================================================================

module tb_weighted_obi;

    localparam CLK_PERIOD = 10;
    localparam LATENCY    = 21;

    reg                clk;
    reg                rst;
    reg                valid_in;
    reg         [31:0] bid_qty_0, bid_qty_1, bid_qty_2, bid_qty_3, bid_qty_4;
    reg         [31:0] ask_qty_0, ask_qty_1, ask_qty_2, ask_qty_3, ask_qty_4;
    reg          [7:0] w_0, w_1, w_2, w_3, w_4;
    wire signed [17:0] wobi_out;
    wire               valid_out;
    wire               zero_vol_err;

    integer pass_count;
    integer fail_count;
    integer vec_fd;
    integer scan_rc;
    integer vec_idx;

    reg [31:0] v_b0, v_b1, v_b2, v_b3, v_b4;
    reg [31:0] v_a0, v_a1, v_a2, v_a3, v_a4;
    reg  [7:0] v_w0, v_w1, v_w2, v_w3, v_w4;
    reg signed [17:0] v_exp_wobi;
    reg v_exp_valid;
    reg v_exp_err;

    weighted_obi dut (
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
        .wobi_out     (wobi_out),
        .valid_out    (valid_out),
        .zero_vol_err (zero_vol_err)
    );

    initial clk = 1'b0;
    always #(CLK_PERIOD / 2) clk = ~clk;

    task clear_inputs;
        begin
            valid_in  = 1'b0;
            bid_qty_0 = 32'd0; bid_qty_1 = 32'd0; bid_qty_2 = 32'd0; bid_qty_3 = 32'd0; bid_qty_4 = 32'd0;
            ask_qty_0 = 32'd0; ask_qty_1 = 32'd0; ask_qty_2 = 32'd0; ask_qty_3 = 32'd0; ask_qty_4 = 32'd0;
            w_0 = 8'd5; w_1 = 8'd4; w_2 = 8'd3; w_3 = 8'd2; w_4 = 8'd1;
        end
    endtask

    task apply_and_check_single;
        input [255:0]       label;
        input [31:0]        b0, b1, b2, b3, b4;
        input [31:0]        a0, a1, a2, a3, a4;
        input  [7:0]        wt0, wt1, wt2, wt3, wt4;
        input signed [17:0] exp_wobi;
        input               exp_valid;
        input               exp_err;
        integer k;
        begin
            @(negedge clk);
            valid_in  = 1'b1;
            bid_qty_0 = b0; bid_qty_1 = b1; bid_qty_2 = b2; bid_qty_3 = b3; bid_qty_4 = b4;
            ask_qty_0 = a0; ask_qty_1 = a1; ask_qty_2 = a2; ask_qty_3 = a3; ask_qty_4 = a4;
            w_0 = wt0; w_1 = wt1; w_2 = wt2; w_3 = wt3; w_4 = wt4;

            @(negedge clk);
            clear_inputs;

            for (k = 0; k < LATENCY - 1; k = k + 1) begin
                @(negedge clk);
            end

            if (wobi_out === exp_wobi && valid_out === exp_valid && zero_vol_err === exp_err) begin
                pass_count = pass_count + 1;
                $display("[PASS] %0s | wobi=%0d valid=%b err=%b", label, wobi_out, valid_out, zero_vol_err);
            end else begin
                fail_count = fail_count + 1;
                $display("[FAIL] %0s | got (wobi=%0d valid=%b err=%b) expected (wobi=%0d valid=%b err=%b)",
                         label, wobi_out, valid_out, zero_vol_err, exp_wobi, exp_valid, exp_err);
            end
        end
    endtask

    initial begin
        $dumpfile("sim/weighted_obi.vcd");
        $dumpvars(0, tb_weighted_obi);

        pass_count = 0;
        fail_count = 0;
        rst        = 1'b1;
        clear_inputs;

        repeat (4) @(negedge clk);
        rst = 1'b0;
        @(negedge clk);

        // Equal weighted sums with w=[5,4,3,2,1]
        apply_and_check_single("Linear_Equal",
            32'd100, 32'd100, 32'd100, 32'd100, 32'd100,
            32'd100, 32'd100, 32'd100, 32'd100, 32'd100,
            8'd5, 8'd4, 8'd3, 8'd2, 8'd1,
            18'sd0, 1'b1, 1'b0);

        // Level-0 heavy bid vs Level-4 heavy ask (same unweighted sum 500 vs 500, but WOBI > 0)
        // wbid = 5*500 = 2500, wask = 1*500 = 500 -> (2500-500)/3000 = 2/3 -> 43691
        apply_and_check_single("TopLevel_Skew_Pos",
            32'd500, 32'd0, 32'd0, 32'd0, 32'd0,
            32'd0,   32'd0, 32'd0, 32'd0, 32'd500,
            8'd5, 8'd4, 8'd3, 8'd2, 8'd1,
            18'sd43691, 1'b1, 1'b0);

        // Only asks -> -1.0 -> -65536
        apply_and_check_single("Max_Negative_Only_Asks",
            32'd0, 32'd0, 32'd0, 32'd0, 32'd0,
            32'd100, 32'd200, 32'd300, 32'd400, 32'd500,
            8'd5, 8'd4, 8'd3, 8'd2, 8'd1,
            -18'sd65536, 1'b1, 1'b0);

        // Zero volume -> error
        apply_and_check_single("Zero_Volume_Error",
            32'd0, 32'd0, 32'd0, 32'd0, 32'd0,
            32'd0, 32'd0, 32'd0, 32'd0, 32'd0,
            8'd5, 8'd4, 8'd3, 8'd2, 8'd1,
            18'sd0, 1'b0, 1'b1);

        // Zero weights -> error (weighted denominator == 0)
        apply_and_check_single("Zero_Weights_Error",
            32'd100, 32'd100, 32'd100, 32'd100, 32'd100,
            32'd100, 32'd100, 32'd100, 32'd100, 32'd100,
            8'd0, 8'd0, 8'd0, 8'd0, 8'd0,
            18'sd0, 1'b0, 1'b1);

        // Max 32-bit quantities with max 8-bit weights (255) -> 0 (overflow stress)
        apply_and_check_single("Max_32bit_Max_8bit_Weights_Equal",
            32'hFFFFFFFF, 32'hFFFFFFFF, 32'hFFFFFFFF, 32'hFFFFFFFF, 32'hFFFFFFFF,
            32'hFFFFFFFF, 32'hFFFFFFFF, 32'hFFFFFFFF, 32'hFFFFFFFF, 32'hFFFFFFFF,
            8'd255, 8'd255, 8'd255, 8'd255, 8'd255,
            18'sd0, 1'b1, 1'b0);

        // Max 32-bit quantities with max 8-bit weights, only bids -> +65536
        apply_and_check_single("Max_32bit_Max_8bit_Weights_Pos1",
            32'hFFFFFFFF, 32'hFFFFFFFF, 32'hFFFFFFFF, 32'hFFFFFFFF, 32'hFFFFFFFF,
            32'd0,        32'd0,        32'd0,        32'd0,        32'd0,
            8'd255, 8'd255, 8'd255, 8'd255, 8'd255,
            18'sd65536, 1'b1, 1'b0);

        // Back-to-back streaming (3 cycles)
        @(negedge clk);
        valid_in = 1'b1; bid_qty_0 = 32'd100; ask_qty_0 = 32'd0;
        w_0 = 8'd5; w_1 = 8'd4; w_2 = 8'd3; w_3 = 8'd2; w_4 = 8'd1;
        @(negedge clk);
        valid_in = 1'b1; bid_qty_0 = 32'd0; ask_qty_0 = 32'd100;
        @(negedge clk);
        clear_inputs;

        repeat (LATENCY - 2) @(negedge clk);
        if (wobi_out === 18'sd65536 && valid_out === 1'b1 && zero_vol_err === 1'b0) pass_count = pass_count + 1;
        else begin fail_count = fail_count + 1; $display("[FAIL] WOBI_B2B_0 got %0d v=%b e=%b", wobi_out, valid_out, zero_vol_err); end

        @(negedge clk);
        if (wobi_out === -18'sd65536 && valid_out === 1'b1 && zero_vol_err === 1'b0) pass_count = pass_count + 1;
        else begin fail_count = fail_count + 1; $display("[FAIL] WOBI_B2B_1 got %0d v=%b e=%b", wobi_out, valid_out, zero_vol_err); end

        @(negedge clk);
        if (wobi_out === 18'sd0 && valid_out === 1'b0 && zero_vol_err === 1'b0) pass_count = pass_count + 1;
        else begin fail_count = fail_count + 1; $display("[FAIL] WOBI_B2B_2_Invalid got %0d v=%b e=%b", wobi_out, valid_out, zero_vol_err); end

        // External Python-generated vectors
        vec_fd = $fopen("sim/wobi_vectors.txt", "r");
        if (vec_fd != 0) begin
            vec_idx = 0;
            while (!$feof(vec_fd)) begin
                scan_rc = $fscanf(vec_fd, "%d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d\n",
                                  v_b0, v_b1, v_b2, v_b3, v_b4,
                                  v_a0, v_a1, v_a2, v_a3, v_a4,
                                  v_w0, v_w1, v_w2, v_w3, v_w4,
                                  v_exp_wobi, v_exp_valid, v_exp_err);
                if (scan_rc == 18) begin
                    apply_and_check_single("PyVector",
                        v_b0, v_b1, v_b2, v_b3, v_b4,
                        v_a0, v_a1, v_a2, v_a3, v_a4,
                        v_w0, v_w1, v_w2, v_w3, v_w4,
                        v_exp_wobi, v_exp_valid, v_exp_err);
                    vec_idx = vec_idx + 1;
                end
            end
            $fclose(vec_fd);
            $display("Verified %0d Python-generated WOBI vectors.", vec_idx);
        end

        $display("============================================================");
        $display("WOBI TEST SUMMARY: %0d PASSED, %0d FAILED", pass_count, fail_count);
        $display("============================================================");
        if (fail_count != 0) $finish_and_return(1);
        $finish;
    end

endmodule
