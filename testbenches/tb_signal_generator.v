`timescale 1ns / 1ps

module tb_signal_generator;

    localparam CLK_PERIOD = 37; // ~27 MHz (37 ns period)

    reg                clk, rst, enable, feature_valid;
    reg  signed [15:0] model_prediction, entry_threshold;
    reg         [15:0] signal_confidence, min_confidence, holding_horizon;
    wire         [1:0] signal_direction;
    wire               signal_valid, signal_expiry;
    wire        [15:0] signal_confidence_out;

    integer pass_count, fail_count, fd, rc;
    reg                v_rst, v_en, v_fv;
    reg  signed [15:0] v_pred, v_eth;
    reg         [15:0] v_conf, v_mconf, v_hor;
    reg          [1:0] v_exp_dir;
    reg                v_exp_val, v_exp_exp;
    reg         [15:0] v_exp_cout;

    signal_generator dut (
        .clk                   (clk),
        .rst                   (rst),
        .enable                (enable),
        .feature_valid         (feature_valid),
        .model_prediction      (model_prediction),
        .signal_confidence     (signal_confidence),
        .entry_threshold       (entry_threshold),
        .min_confidence        (min_confidence),
        .holding_horizon       (holding_horizon),
        .signal_direction      (signal_direction),
        .signal_valid          (signal_valid),
        .signal_expiry         (signal_expiry),
        .signal_confidence_out (signal_confidence_out)
    );

    initial clk = 1'b0;
    always #(CLK_PERIOD / 2) clk = ~clk;

    initial begin
        $dumpfile("sim/signal_generator.vcd");
        $dumpvars(0, tb_signal_generator);

        pass_count = 0; fail_count = 0;
        rst = 1'b1; enable = 1'b0; feature_valid = 1'b0;
        model_prediction = 16'sd0; signal_confidence = 16'd0;
        entry_threshold = 16'sd64; min_confidence = 16'd128; holding_horizon = 16'd3;
        repeat (2) @(negedge clk);

        fd = $fopen("sim/siggen_vectors.txt", "r");
        if (fd == 0) begin
            $display("[FAIL] Could not open sim/siggen_vectors.txt");
            $finish_and_return(1);
        end

        while (!$feof(fd)) begin
            rc = $fscanf(fd, "%d %d %d %d %d %d %d %d %d %d %d %d\n",
                         v_rst, v_en, v_fv, v_pred, v_conf, v_eth, v_mconf, v_hor,
                         v_exp_dir, v_exp_val, v_exp_exp, v_exp_cout);
            if (rc == 12) begin
                @(negedge clk);
                rst               = v_rst;
                enable            = v_en;
                feature_valid     = v_fv;
                model_prediction  = v_pred;
                signal_confidence = v_conf;
                entry_threshold   = v_eth;
                min_confidence    = v_mconf;
                holding_horizon   = v_hor;
                @(posedge clk);
                #1;
                if (signal_direction === v_exp_dir && signal_valid === v_exp_val &&
                    signal_expiry === v_exp_exp && signal_confidence_out === v_exp_cout) begin
                    pass_count = pass_count + 1;
                end else begin
                    fail_count = fail_count + 1;
                    $display("[FAIL] got (dir=%0d val=%b exp=%b cout=%0d) expected (%0d %b %b %0d)",
                             signal_direction, signal_valid, signal_expiry, signal_confidence_out,
                             v_exp_dir, v_exp_val, v_exp_exp, v_exp_cout);
                end
            end
        end
        $fclose(fd);
        $display("SIGNAL_GENERATOR SUMMARY: %0d PASSED, %0d FAILED", pass_count, fail_count);
        if (fail_count != 0) $finish_and_return(1);
        $finish;
    end

endmodule
