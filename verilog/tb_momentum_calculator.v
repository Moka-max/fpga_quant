`timescale 1ns / 1ps

module tb_momentum_calculator;

    localparam CLK_PERIOD = 10;
    localparam MAX_WINDOW = 64;

    reg                clk, rst, valid_in;
    reg         [31:0] price_in;
    reg          [6:0] window_k;
    wire signed [32:0] momentum_out;
    wire               valid_out, warmup_pending, window_err;

    integer pass_count, fail_count;
    integer vec_fd, scan_rc, vec_idx;
    reg        [31:0] v_p;
    reg         [6:0] v_k;
    reg               v_vin;
    reg signed [32:0] v_exp_m;
    reg               v_exp_v, v_exp_wp, v_exp_we;

    momentum_calculator #(.MAX_WINDOW(MAX_WINDOW)) dut (
        .clk            (clk),
        .rst            (rst),
        .valid_in       (valid_in),
        .price_in       (price_in),
        .window_k       (window_k),
        .momentum_out   (momentum_out),
        .valid_out      (valid_out),
        .warmup_pending (warmup_pending),
        .window_err     (window_err)
    );

    initial clk = 1'b0;
    always #(CLK_PERIOD / 2) clk = ~clk;

    task step_and_check;
        input [255:0]       label;
        input               vin;
        input        [31:0] p;
        input         [6:0] k;
        input signed [32:0] exp_m;
        input               exp_v, exp_wp, exp_we;
        begin
            @(negedge clk);
            valid_in = vin;
            price_in = p;
            window_k = k;
            @(negedge clk);
            valid_in = 1'b0;
            if (momentum_out === exp_m && valid_out === exp_v &&
                warmup_pending === exp_wp && window_err === exp_we) begin
                pass_count = pass_count + 1;
                $display("[PASS] %0s | m=%0d v=%b wp=%b we=%b", label, momentum_out, valid_out, warmup_pending, window_err);
            end else begin
                fail_count = fail_count + 1;
                $display("[FAIL] %0s | got (m=%0d v=%b wp=%b we=%b) exp (m=%0d v=%b wp=%b we=%b)",
                         label, momentum_out, valid_out, warmup_pending, window_err,
                         exp_m, exp_v, exp_wp, exp_we);
            end
        end
    endtask

    initial begin
        $dumpfile("sim/momentum_calculator.vcd");
        $dumpvars(0, tb_momentum_calculator);

        pass_count = 0; fail_count = 0;
        rst = 1'b1; valid_in = 1'b0; price_in = 32'd0; window_k = 7'd3;
        repeat (3) @(negedge clk);
        rst = 1'b0;

        // Window error checks
        step_and_check("Window_Zero_Err", 1'b1, 32'd100, 7'd0,  33'sd0, 1'b0, 1'b0, 1'b1);
        step_and_check("Window_Over_Err", 1'b1, 32'd100, 7'd65, 33'sd0, 1'b0, 1'b0, 1'b1);

        // Warmup for k=3 (needs 3 valid samples before 4th emits momentum)
        step_and_check("Warmup_1", 1'b1, 32'd1000, 7'd3, 33'sd0, 1'b0, 1'b1, 1'b0);
        // Interleaved invalid cycle must NOT advance history
        step_and_check("Invalid_Cycle_Hold", 1'b0, 32'd9999, 7'd3, 33'sd0, 1'b0, 1'b0, 1'b0);
        step_and_check("Warmup_2", 1'b1, 32'd1010, 7'd3, 33'sd0, 1'b0, 1'b1, 1'b0);
        step_and_check("Warmup_3", 1'b1, 32'd1025, 7'd3, 33'sd0, 1'b0, 1'b1, 1'b0);

        // Sample 4: 1050 - 1000 = +50
        step_and_check("Pos_Mom_k3", 1'b1, 32'd1050, 7'd3, 33'sd50, 1'b1, 1'b0, 1'b0);
        // Sample 5: 990 - 1010 = -20
        step_and_check("Neg_Mom_k3", 1'b1, 32'd990, 7'd3, -33'sd20, 1'b1, 1'b0, 1'b0);
        // Dynamic window switch to k=1: 995 - 990 = +5
        step_and_check("Switch_k1", 1'b1, 32'd995, 7'd1, 33'sd5, 1'b1, 1'b0, 1'b0);

        // Reset clears history
        @(negedge clk); rst = 1'b1;
        @(negedge clk); rst = 1'b0;

        // External Python-generated streaming sequence (back-to-back)
        vec_fd = $fopen("sim/momentum_vectors.txt", "r");
        if (vec_fd != 0) begin
            vec_idx = 0;
            while (!$feof(vec_fd)) begin
                scan_rc = $fscanf(vec_fd, "%d %d %d %d %d %d %d\n",
                                  v_vin, v_p, v_k, v_exp_m, v_exp_v, v_exp_wp, v_exp_we);
                if (scan_rc == 7) begin
                    step_and_check("PySeq", v_vin, v_p, v_k, v_exp_m, v_exp_v, v_exp_wp, v_exp_we);
                    vec_idx = vec_idx + 1;
                end
            end
            $fclose(vec_fd);
            $display("Verified %0d Python-generated momentum steps.", vec_idx);
        end

        $display("MOMENTUM TEST SUMMARY: %0d PASSED, %0d FAILED", pass_count, fail_count);
        if (fail_count != 0) $finish_and_return(1);
        $finish;
    end

endmodule
