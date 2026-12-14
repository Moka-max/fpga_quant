`timescale 1ns / 1ps

module tb_spread_calculator;

    localparam CLK_PERIOD = 10;

    reg                clk, rst, valid_in;
    reg         [31:0] bid_price_0, ask_price_0;
    wire signed [32:0] spread_out;
    wire               valid_out, invalid_err;

    integer pass_count, fail_count;
    integer vec_fd, scan_rc, vec_idx;
    reg        [31:0] v_bid, v_ask;
    reg signed [32:0] v_exp_spread;
    reg               v_exp_valid, v_exp_err;

    spread_calculator dut (
        .clk         (clk),
        .rst         (rst),
        .valid_in    (valid_in),
        .bid_price_0 (bid_price_0),
        .ask_price_0 (ask_price_0),
        .spread_out  (spread_out),
        .valid_out   (valid_out),
        .invalid_err (invalid_err)
    );

    initial clk = 1'b0;
    always #(CLK_PERIOD / 2) clk = ~clk;

    task check_case;
        input [255:0]       label;
        input        [31:0] b, a;
        input signed [32:0] exp_sp;
        input               exp_v, exp_e;
        begin
            @(negedge clk);
            valid_in    = 1'b1;
            bid_price_0 = b;
            ask_price_0 = a;
            @(negedge clk);
            valid_in    = 1'b0;
            if (spread_out === exp_sp && valid_out === exp_v && invalid_err === exp_e) begin
                pass_count = pass_count + 1;
                $display("[PASS] %0s | spread=%0d valid=%b err=%b", label, spread_out, valid_out, invalid_err);
            end else begin
                fail_count = fail_count + 1;
                $display("[FAIL] %0s | got (sp=%0d v=%b e=%b) exp (sp=%0d v=%b e=%b)",
                         label, spread_out, valid_out, invalid_err, exp_sp, exp_v, exp_e);
            end
        end
    endtask

    initial begin
        $dumpfile("sim/spread_calculator.vcd");
        $dumpvars(0, tb_spread_calculator);
        pass_count = 0; fail_count = 0;
        rst = 1'b1; valid_in = 1'b0; bid_price_0 = 32'd0; ask_price_0 = 32'd0;
        repeat (3) @(negedge clk);
        rst = 1'b0;

        check_case("Normal_Spread_5", 32'd2450000, 32'd2450005, 33'sd5, 1'b1, 1'b0);
        check_case("Wide_Spread", 32'd100, 32'hFFFFFFFF, 33'sd4294967195, 1'b1, 1'b0);
        check_case("Zero_Ask_Err", 32'd2450000, 32'd0, 33'sd0, 1'b0, 1'b1);
        // Crossed book: ask < bid -> negative signed spread, valid=0, err=1
        check_case("Crossed_Signed_Neg", 32'd2450010, 32'd2450000, -33'sd10, 1'b0, 1'b1);
        check_case("Locked_Zero_Err", 32'd2450000, 32'd2450000, 33'sd0, 1'b0, 1'b1);

        vec_fd = $fopen("sim/spread_vectors.txt", "r");
        if (vec_fd != 0) begin
            vec_idx = 0;
            while (!$feof(vec_fd)) begin
                scan_rc = $fscanf(vec_fd, "%d %d %d %d %d\n", v_bid, v_ask, v_exp_spread, v_exp_valid, v_exp_err);
                if (scan_rc == 5) begin
                    check_case("PyVector", v_bid, v_ask, v_exp_spread, v_exp_valid, v_exp_err);
                    vec_idx = vec_idx + 1;
                end
            end
            $fclose(vec_fd);
            $display("Verified %0d Python-generated spread vectors.", vec_idx);
        end

        $display("SPREAD TEST SUMMARY: %0d PASSED, %0d FAILED", pass_count, fail_count);
        if (fail_count != 0) $finish_and_return(1);
        $finish;
    end

endmodule
