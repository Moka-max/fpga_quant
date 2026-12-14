`timescale 1ns / 1ps

// =============================================================================
// Testbench: tb_obi_calculator
// Description:
//   Independent self-checking testbench for obi_calculator.
//   Covers all PRD Section 12.1 & 12.2 cases, rounding boundaries,
//   max 32-bit quantities, back-to-back streaming, invalid cycles,
//   mid-pipeline reset, and Python-generated vector verification.
// =============================================================================

module tb_obi_calculator;

    localparam CLK_PERIOD = 10; // 100 MHz
    localparam LATENCY    = 20;

    reg                clk;
    reg                rst;
    reg                valid_in;
    reg         [31:0] bid_qty_0, bid_qty_1, bid_qty_2, bid_qty_3, bid_qty_4;
    reg         [31:0] ask_qty_0, ask_qty_1, ask_qty_2, ask_qty_3, ask_qty_4;
    wire signed [17:0] obi_out;
    wire               valid_out;
    wire               zero_vol_err;

    integer pass_count;
    integer fail_count;
    integer vec_fd;
    integer scan_rc;
    integer vec_idx;

    reg [31:0] v_b0, v_b1, v_b2, v_b3, v_b4;
    reg [31:0] v_a0, v_a1, v_a2, v_a3, v_a4;
    reg signed [17:0] v_exp_obi;
    reg v_exp_valid;
    reg v_exp_err;

    obi_calculator dut (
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
        .obi_out      (obi_out),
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
        end
    endtask

    task apply_and_check_single;
        input [255:0]      label;
        input [31:0]       b0, b1, b2, b3, b4;
        input [31:0]       a0, a1, a2, a3, a4;
        input signed [17:0] exp_obi;
        input              exp_valid;
        input              exp_err;
        integer k;
        begin
            @(negedge clk);
            valid_in  = 1'b1;
            bid_qty_0 = b0; bid_qty_1 = b1; bid_qty_2 = b2; bid_qty_3 = b3; bid_qty_4 = b4;
            ask_qty_0 = a0; ask_qty_1 = a1; ask_qty_2 = a2; ask_qty_3 = a3; ask_qty_4 = a4;

            @(negedge clk);
            clear_inputs;

            for (k = 0; k < LATENCY - 1; k = k + 1) begin
                @(negedge clk);
            end

            if (obi_out === exp_obi && valid_out === exp_valid && zero_vol_err === exp_err) begin
                pass_count = pass_count + 1;
                $display("[PASS] %0s | obi=%0d valid=%b err=%b", label, obi_out, valid_out, zero_vol_err);
            end else begin
                fail_count = fail_count + 1;
                $display("[FAIL] %0s | got (obi=%0d valid=%b err=%b) expected (obi=%0d valid=%b err=%b)",
                         label, obi_out, valid_out, zero_vol_err, exp_obi, exp_valid, exp_err);
            end
        end
    endtask

    initial begin
        $dumpfile("sim/obi_calculator.vcd");
        $dumpvars(0, tb_obi_calculator);

        pass_count = 0;
        fail_count = 0;
        rst        = 1'b1;
        clear_inputs;

        repeat (4) @(negedge clk);
        rst = 1'b0;
        @(negedge clk);

        // ---------------------------------------------------------------------
        // 1. Core Functional & Boundary Cases (PRD Sec. 12.1 & 12.2)
        // ---------------------------------------------------------------------
        // Equal quantities: 1000 vs 1000 -> 0
        apply_and_check_single("Equal_1000_vs_1000",
            32'd200, 32'd200, 32'd200, 32'd200, 32'd200,
            32'd200, 32'd200, 32'd200, 32'd200, 32'd200,
            18'sd0, 1'b1, 1'b0);

        // Positive imbalance: 1500 vs 1000 -> +0.2 -> round(0.2 * 65536) = +13107
        apply_and_check_single("Positive_Imbalance_0.2",
            32'd500, 32'd400, 32'd300, 32'd200, 32'd100,
            32'd300, 32'd200, 32'd250, 32'd150, 32'd100,
            18'sd13107, 1'b1, 1'b0);

        // Negative imbalance: 1000 vs 1500 -> -0.2 -> -13107
        apply_and_check_single("Negative_Imbalance_-0.2",
            32'd300, 32'd200, 32'd250, 32'd150, 32'd100,
            32'd500, 32'd400, 32'd300, 32'd200, 32'd100,
            -18'sd13107, 1'b1, 1'b0);

        // Maximum positive imbalance: only bids -> +1.0 -> +65536
        apply_and_check_single("Max_Positive_Only_Bids",
            32'd1000, 32'd0, 32'd0, 32'd0, 32'd0,
            32'd0,    32'd0, 32'd0, 32'd0, 32'd0,
            18'sd65536, 1'b1, 1'b0);

        // Maximum negative imbalance: only asks -> -1.0 -> -65536
        apply_and_check_single("Max_Negative_Only_Asks",
            32'd0,    32'd0, 32'd0, 32'd0, 32'd0,
            32'd1000, 32'd0, 32'd0, 32'd0, 32'd0,
            -18'sd65536, 1'b1, 1'b0);

        // Zero volume -> obi_out=0, valid_out=0, zero_vol_err=1
        apply_and_check_single("Zero_Volume_Error",
            32'd0, 32'd0, 32'd0, 32'd0, 32'd0,
            32'd0, 32'd0, 32'd0, 32'd0, 32'd0,
            18'sd0, 1'b0, 1'b1);

        // Maximum 32-bit input quantities: equal -> 0
        apply_and_check_single("Max_32bit_Equal",
            32'hFFFFFFFF, 32'hFFFFFFFF, 32'hFFFFFFFF, 32'hFFFFFFFF, 32'hFFFFFFFF,
            32'hFFFFFFFF, 32'hFFFFFFFF, 32'hFFFFFFFF, 32'hFFFFFFFF, 32'hFFFFFFFF,
            18'sd0, 1'b1, 1'b0);

        // Maximum 32-bit input quantities: only bids -> +65536
        apply_and_check_single("Max_32bit_Only_Bids",
            32'hFFFFFFFF, 32'hFFFFFFFF, 32'hFFFFFFFF, 32'hFFFFFFFF, 32'hFFFFFFFF,
            32'd0,        32'd0,        32'd0,        32'd0,        32'd0,
            18'sd65536, 1'b1, 1'b0);

        // Maximum 32-bit input quantities: only asks -> -65536
        apply_and_check_single("Max_32bit_Only_Asks",
            32'd0,        32'd0,        32'd0,        32'd0,        32'd0,
            32'hFFFFFFFF, 32'hFFFFFFFF, 32'hFFFFFFFF, 32'hFFFFFFFF, 32'hFFFFFFFF,
            -18'sd65536, 1'b1, 1'b0);

        // ---------------------------------------------------------------------
        // 2. Rounding Boundary Cases (Round-Half-Away-From-Zero)
        // ---------------------------------------------------------------------
        // diff=2, denom=262144 -> 1/131072 = exact 0.5 LSB -> rounds to +1
        apply_and_check_single("Round_Half_Up_Pos",
            32'd131073, 32'd0, 32'd0, 32'd0, 32'd0,
            32'd131071, 32'd0, 32'd0, 32'd0, 32'd0,
            18'sd1, 1'b1, 1'b0);

        // diff=-2, denom=262144 -> -1/131072 = exact -0.5 LSB -> rounds to -1
        apply_and_check_single("Round_Half_Away_Neg",
            32'd131071, 32'd0, 32'd0, 32'd0, 32'd0,
            32'd131073, 32'd0, 32'd0, 32'd0, 32'd0,
            -18'sd1, 1'b1, 1'b0);

        // diff=1, denom=131073 -> < 0.5 LSB -> rounds to 0
        apply_and_check_single("Round_Below_Half_Pos",
            32'd65537, 32'd0, 32'd0, 32'd0, 32'd0,
            32'd65536, 32'd0, 32'd0, 32'd0, 32'd0,
            18'sd0, 1'b1, 1'b0);

        // ---------------------------------------------------------------------
        // 3. Back-to-Back Transactions + Invalid Cycle Interleaving
        // ---------------------------------------------------------------------
        // Cycle T+0: +1.0, T+1: -1.0, T+2: invalid, T+3: zero-vol, T+4: +0.2
        @(negedge clk);
        valid_in = 1'b1; bid_qty_0 = 32'd100; ask_qty_0 = 32'd0;
        @(negedge clk);
        valid_in = 1'b1; bid_qty_0 = 32'd0;   ask_qty_0 = 32'd100;
        @(negedge clk);
        clear_inputs; // invalid cycle
        @(negedge clk);
        valid_in = 1'b1; bid_qty_0 = 32'd0;   ask_qty_0 = 32'd0; // zero vol
        @(negedge clk);
        valid_in = 1'b1; bid_qty_0 = 32'd1500; ask_qty_0 = 32'd1000; // +0.2
        @(negedge clk);
        clear_inputs;

        // Wait remaining cycles for T+0 result (20 posedges after T+0 negedge)
        repeat (LATENCY - 5) @(negedge clk);

        if (obi_out === 18'sd65536 && valid_out === 1'b1 && zero_vol_err === 1'b0) pass_count = pass_count + 1;
        else begin fail_count = fail_count + 1; $display("[FAIL] B2B_0 got %0d v=%b e=%b", obi_out, valid_out, zero_vol_err); end

        @(negedge clk);
        if (obi_out === -18'sd65536 && valid_out === 1'b1 && zero_vol_err === 1'b0) pass_count = pass_count + 1;
        else begin fail_count = fail_count + 1; $display("[FAIL] B2B_1 got %0d v=%b e=%b", obi_out, valid_out, zero_vol_err); end

        @(negedge clk);
        if (obi_out === 18'sd0 && valid_out === 1'b0 && zero_vol_err === 1'b0) pass_count = pass_count + 1;
        else begin fail_count = fail_count + 1; $display("[FAIL] B2B_2_Invalid got %0d v=%b e=%b", obi_out, valid_out, zero_vol_err); end

        @(negedge clk);
        if (obi_out === 18'sd0 && valid_out === 1'b0 && zero_vol_err === 1'b1) pass_count = pass_count + 1;
        else begin fail_count = fail_count + 1; $display("[FAIL] B2B_3_ZeroVol got %0d v=%b e=%b", obi_out, valid_out, zero_vol_err); end

        @(negedge clk);
        if (obi_out === 18'sd13107 && valid_out === 1'b1 && zero_vol_err === 1'b0) pass_count = pass_count + 1;
        else begin fail_count = fail_count + 1; $display("[FAIL] B2B_4_+0.2 got %0d v=%b e=%b", obi_out, valid_out, zero_vol_err); end

        // ---------------------------------------------------------------------
        // 4. Mid-Pipeline Synchronous Reset Test
        // ---------------------------------------------------------------------
        @(negedge clk);
        valid_in = 1'b1; bid_qty_0 = 32'd500; ask_qty_0 = 32'd100;
        @(negedge clk);
        clear_inputs;
        repeat (5) @(negedge clk);
        rst = 1'b1;
        @(negedge clk);
        rst = 1'b0;
        repeat (LATENCY) @(negedge clk);
        if (obi_out === 18'sd0 && valid_out === 1'b0 && zero_vol_err === 1'b0) begin
            pass_count = pass_count + 1;
            $display("[PASS] Mid_Pipeline_Reset");
        end else begin
            fail_count = fail_count + 1;
            $display("[FAIL] Mid_Pipeline_Reset got obi=%0d v=%b e=%b", obi_out, valid_out, zero_vol_err);
        end

        // ---------------------------------------------------------------------
        // 5. Python-Generated Vector File Verification (sim/obi_vectors.txt)
        // ---------------------------------------------------------------------
        vec_fd = $fopen("sim/obi_vectors.txt", "r");
        if (vec_fd != 0) begin
            vec_idx = 0;
            while (!$feof(vec_fd)) begin
                scan_rc = $fscanf(vec_fd, "%d %d %d %d %d %d %d %d %d %d %d %d %d\n",
                                  v_b0, v_b1, v_b2, v_b3, v_b4,
                                  v_a0, v_a1, v_a2, v_a3, v_a4,
                                  v_exp_obi, v_exp_valid, v_exp_err);
                if (scan_rc == 13) begin
                    apply_and_check_single("PyVector",
                        v_b0, v_b1, v_b2, v_b3, v_b4,
                        v_a0, v_a1, v_a2, v_a3, v_a4,
                        v_exp_obi, v_exp_valid, v_exp_err);
                    vec_idx = vec_idx + 1;
                end
            end
            $fclose(vec_fd);
            $display("Verified %0d Python-generated test vectors.", vec_idx);
        end else begin
            $display("[INFO] sim/obi_vectors.txt not found; skipped external vector file.");
        end

        $display("============================================================");
        $display("TEST SUMMARY: %0d PASSED, %0d FAILED", pass_count, fail_count);
        $display("============================================================");
        if (fail_count != 0) $finish_and_return(1);
        $finish;
    end

endmodule
