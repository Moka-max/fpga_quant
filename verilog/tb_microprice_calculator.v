`timescale 1ns / 1ps

module tb_microprice_calculator;

    localparam CLK_PERIOD = 10;
    localparam LATENCY    = 35;

    reg         clk, rst, valid_in;
    reg  [31:0] bid_price_0, ask_price_0, bid_qty_0, ask_qty_0;
    wire [31:0] microprice_out;
    wire        valid_out, invalid_err;

    integer pass_count, fail_count;
    integer vec_fd, scan_rc, vec_idx;
    reg [31:0] v_bp, v_ap, v_bq, v_aq, v_exp_mp;
    reg        v_exp_v, v_exp_e;

    microprice_calculator dut (
        .clk            (clk),
        .rst            (rst),
        .valid_in       (valid_in),
        .bid_price_0    (bid_price_0),
        .ask_price_0    (ask_price_0),
        .bid_qty_0      (bid_qty_0),
        .ask_qty_0      (ask_qty_0),
        .microprice_out (microprice_out),
        .valid_out      (valid_out),
        .invalid_err    (invalid_err)
    );

    initial clk = 1'b0;
    always #(CLK_PERIOD / 2) clk = ~clk;

    task clear_inputs;
        begin
            valid_in    = 1'b0;
            bid_price_0 = 32'd0;
            ask_price_0 = 32'd0;
            bid_qty_0   = 32'd0;
            ask_qty_0   = 32'd0;
        end
    endtask

    task apply_and_check;
        input [255:0] label;
        input [31:0]  bp, ap, bq, aq, exp_mp;
        input         exp_v, exp_e;
        integer k;
        begin
            @(negedge clk);
            valid_in    = 1'b1;
            bid_price_0 = bp;
            ask_price_0 = ap;
            bid_qty_0   = bq;
            ask_qty_0   = aq;

            @(negedge clk);
            clear_inputs;

            for (k = 0; k < LATENCY - 1; k = k + 1) begin
                @(negedge clk);
            end

            if (microprice_out === exp_mp && valid_out === exp_v && invalid_err === exp_e) begin
                pass_count = pass_count + 1;
                $display("[PASS] %0s | mp=%0d v=%b e=%b", label, microprice_out, valid_out, invalid_err);
            end else begin
                fail_count = fail_count + 1;
                $display("[FAIL] %0s | got (mp=%0d v=%b e=%b) exp (mp=%0d v=%b e=%b)",
                         label, microprice_out, valid_out, invalid_err, exp_mp, exp_v, exp_e);
            end
        end
    endtask

    initial begin
        $dumpfile("sim/microprice_calculator.vcd");
        $dumpvars(0, tb_microprice_calculator);

        pass_count = 0; fail_count = 0;
        rst = 1'b1; clear_inputs;
        repeat (4) @(negedge clk);
        rst = 1'b0;

        // PRD Example (in paise): Bid=10000 (100.00), Ask=10200 (102.00), Qb=900, Qa=100 -> 10180 (101.80)
        apply_and_check("PRD_Example_101_80", 32'd10000, 32'd10200, 32'd900, 32'd100, 32'd10180, 1'b1, 1'b0);
        // Equal quantities -> midprice
        apply_and_check("Equal_Qty_Mid", 32'd2450000, 32'd2450010, 32'd500, 32'd500, 32'd2450005, 1'b1, 1'b0);
        // Zero ask qty -> P_ask
        apply_and_check("Only_Bid_Qty_P_Ask", 32'd2450000, 32'd2450010, 32'd500, 32'd0, 32'd2450010, 1'b1, 1'b0);
        // Zero bid qty -> P_bid
        apply_and_check("Only_Ask_Qty_P_Bid", 32'd2450000, 32'd2450010, 32'd0, 32'd500, 32'd2450000, 1'b1, 1'b0);
        // Zero volume -> error
        apply_and_check("Zero_Volume_Err", 32'd2450000, 32'd2450010, 32'd0, 32'd0, 32'd0, 1'b0, 1'b1);
        // Crossed book -> error
        apply_and_check("Crossed_Book_Err", 32'd2450010, 32'd2450000, 32'd500, 32'd500, 32'd0, 1'b0, 1'b1);
        // Max 32-bit overflow stress
        apply_and_check("Max_32bit_Stress", 32'hFFFFFF00, 32'hFFFFFFFF, 32'hFFFFFFFF, 32'hFFFFFFFF, 32'hFFFFFF80, 1'b1, 1'b0);

        // Back-to-back streaming (3 cycles)
        @(negedge clk);
        valid_in = 1'b1; bid_price_0 = 32'd10000; ask_price_0 = 32'd10200; bid_qty_0 = 32'd900; ask_qty_0 = 32'd100;
        @(negedge clk);
        valid_in = 1'b1; bid_price_0 = 32'd10000; ask_price_0 = 32'd10200; bid_qty_0 = 32'd100; ask_qty_0 = 32'd900;
        @(negedge clk);
        clear_inputs;

        repeat (LATENCY - 2) @(negedge clk);
        if (microprice_out === 32'd10180 && valid_out === 1'b1 && invalid_err === 1'b0) pass_count = pass_count + 1;
        else begin fail_count = fail_count + 1; $display("[FAIL] MP_B2B_0 got %0d v=%b e=%b", microprice_out, valid_out, invalid_err); end

        @(negedge clk);
        if (microprice_out === 32'd10020 && valid_out === 1'b1 && invalid_err === 1'b0) pass_count = pass_count + 1;
        else begin fail_count = fail_count + 1; $display("[FAIL] MP_B2B_1 got %0d v=%b e=%b", microprice_out, valid_out, invalid_err); end

        // Mid-pipeline reset
        @(negedge clk);
        valid_in = 1'b1; bid_price_0 = 32'd10000; ask_price_0 = 32'd10200; bid_qty_0 = 32'd900; ask_qty_0 = 32'd100;
        @(negedge clk);
        clear_inputs;
        repeat (5) @(negedge clk);
        rst = 1'b1;
        @(negedge clk);
        rst = 1'b0;
        repeat (LATENCY) @(negedge clk);
        if (microprice_out === 32'd0 && valid_out === 1'b0 && invalid_err === 1'b0) pass_count = pass_count + 1;
        else begin fail_count = fail_count + 1; $display("[FAIL] MP_Reset got %0d v=%b e=%b", microprice_out, valid_out, invalid_err); end

        // External Python vectors
        vec_fd = $fopen("sim/microprice_vectors.txt", "r");
        if (vec_fd != 0) begin
            vec_idx = 0;
            while (!$feof(vec_fd)) begin
                scan_rc = $fscanf(vec_fd, "%d %d %d %d %d %d %d\n",
                                  v_bp, v_ap, v_bq, v_aq, v_exp_mp, v_exp_v, v_exp_e);
                if (scan_rc == 7) begin
                    apply_and_check("PyVector", v_bp, v_ap, v_bq, v_aq, v_exp_mp, v_exp_v, v_exp_e);
                    vec_idx = vec_idx + 1;
                end
            end
            $fclose(vec_fd);
            $display("Verified %0d Python-generated microprice vectors.", vec_idx);
        end

        $display("MICROPRICE TEST SUMMARY: %0d PASSED, %0d FAILED", pass_count, fail_count);
        if (fail_count != 0) $finish_and_return(1);
        $finish;
    end

endmodule
