`timescale 1ns / 1ps

module tb_midprice_calculator;

    localparam CLK_PERIOD = 10;

    reg         clk, rst, valid_in;
    reg  [31:0] bid_price_0, ask_price_0;
    wire [31:0] mid_price_out;
    wire        valid_out, invalid_err;

    integer pass_count, fail_count;
    integer vec_fd, scan_rc, vec_idx;
    reg [31:0] v_bid, v_ask, v_exp_mid;
    reg        v_exp_valid, v_exp_err;

    midprice_calculator dut (
        .clk           (clk),
        .rst           (rst),
        .valid_in      (valid_in),
        .bid_price_0   (bid_price_0),
        .ask_price_0   (ask_price_0),
        .mid_price_out (mid_price_out),
        .valid_out     (valid_out),
        .invalid_err   (invalid_err)
    );

    initial clk = 1'b0;
    always #(CLK_PERIOD / 2) clk = ~clk;

    task check_case;
        input [255:0] label;
        input [31:0]  b, a, exp_mid;
        input         exp_v, exp_e;
        begin
            @(negedge clk);
            valid_in    = 1'b1;
            bid_price_0 = b;
            ask_price_0 = a;
            @(negedge clk);
            valid_in    = 1'b0;
            if (mid_price_out === exp_mid && valid_out === exp_v && invalid_err === exp_e) begin
                pass_count = pass_count + 1;
                $display("[PASS] %0s | mid=%0d valid=%b err=%b", label, mid_price_out, valid_out, invalid_err);
            end else begin
                fail_count = fail_count + 1;
                $display("[FAIL] %0s | got (mid=%0d v=%b e=%b) exp (mid=%0d v=%b e=%b)",
                         label, mid_price_out, valid_out, invalid_err, exp_mid, exp_v, exp_e);
            end
        end
    endtask

    initial begin
        $dumpfile("sim/midprice_calculator.vcd");
        $dumpvars(0, tb_midprice_calculator);
        pass_count = 0; fail_count = 0;
        rst = 1'b1; valid_in = 1'b0; bid_price_0 = 32'd0; ask_price_0 = 32'd0;
        repeat (3) @(negedge clk);
        rst = 1'b0;

        // Even sum: (2450000 + 2450010)/2 = 2450005
        check_case("Even_Sum_NIFTY", 32'd2450000, 32'd2450010, 32'd2450005, 1'b1, 1'b0);
        // Odd sum (round half up): (2450000 + 2450005 + 1)/2 = 2450003
        check_case("Odd_Sum_RoundUp", 32'd2450000, 32'd2450005, 32'd2450003, 1'b1, 1'b0);
        // Max 32-bit overflow check: (FFFFFFFF - 1 + FFFFFFFF + 1)/2 = FFFFFFFF
        check_case("Max_32bit_NoOverflow", 32'hFFFFFFFE, 32'hFFFFFFFF, 32'hFFFFFFFF, 1'b1, 1'b0);
        // Zero bid error
        check_case("Zero_Bid_Err", 32'd0, 32'd2450005, 32'd0, 1'b0, 1'b1);
        // Crossed book error (bid > ask)
        check_case("Crossed_Book_Err", 32'd2450010, 32'd2450000, 32'd0, 1'b0, 1'b1);
        // Locked book error (bid == ask)
        check_case("Locked_Book_Err", 32'd2450000, 32'd2450000, 32'd0, 1'b0, 1'b1);

        // External Python vectors
        vec_fd = $fopen("sim/midprice_vectors.txt", "r");
        if (vec_fd != 0) begin
            vec_idx = 0;
            while (!$feof(vec_fd)) begin
                scan_rc = $fscanf(vec_fd, "%d %d %d %d %d\n", v_bid, v_ask, v_exp_mid, v_exp_valid, v_exp_err);
                if (scan_rc == 5) begin
                    check_case("PyVector", v_bid, v_ask, v_exp_mid, v_exp_valid, v_exp_err);
                    vec_idx = vec_idx + 1;
                end
            end
            $fclose(vec_fd);
            $display("Verified %0d Python-generated midprice vectors.", vec_idx);
        end

        $display("MIDPRICE TEST SUMMARY: %0d PASSED, %0d FAILED", pass_count, fail_count);
        if (fail_count != 0) $finish_and_return(1);
        $finish;
    end

endmodule
