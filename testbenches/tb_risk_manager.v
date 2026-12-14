`timescale 1ns / 1ps

module tb_risk_manager;

    localparam CLK_PERIOD = 37; // ~27 MHz

    reg                clk, rst, trading_enable, emergency_stop, signal_valid;
    reg          [1:0] proposed_direction;
    reg         [15:0] proposed_quantity, max_order_qty, max_abs_inventory;
    reg  signed [15:0] current_inventory;
    reg  signed [31:0] realized_pnl, unrealized_pnl, min_pnl_limit;
    wire         [1:0] approved_direction;
    wire        [15:0] approved_quantity;
    wire               order_approved, kill_switch;
    wire         [3:0] risk_status;

    integer pass_count, fail_count, fd, rc;
    reg                v_rst, v_ten, v_est, v_sval;
    reg          [1:0] v_pdir, v_exp_dir;
    reg         [15:0] v_pqty, v_mqty, v_minv, v_exp_qty;
    reg  signed [15:0] v_cinv;
    reg  signed [31:0] v_rpnl, v_upnl, v_plim;
    reg                v_exp_app, v_exp_kill;
    reg          [3:0] v_exp_stat;

    risk_manager dut (
        .clk                (clk),
        .rst                (rst),
        .trading_enable     (trading_enable),
        .emergency_stop     (emergency_stop),
        .proposed_direction (proposed_direction),
        .proposed_quantity  (proposed_quantity),
        .current_inventory  (current_inventory),
        .realized_pnl       (realized_pnl),
        .unrealized_pnl     (unrealized_pnl),
        .signal_valid       (signal_valid),
        .max_order_qty      (max_order_qty),
        .max_abs_inventory  (max_abs_inventory),
        .min_pnl_limit      (min_pnl_limit),
        .approved_direction (approved_direction),
        .approved_quantity  (approved_quantity),
        .order_approved     (order_approved),
        .kill_switch        (kill_switch),
        .risk_status        (risk_status)
    );

    initial clk = 1'b0;
    always #(CLK_PERIOD / 2) clk = ~clk;

    initial begin
        $dumpfile("sim/risk_manager.vcd");
        $dumpvars(0, tb_risk_manager);

        pass_count = 0; fail_count = 0;
        rst = 1'b1; trading_enable = 1'b0; emergency_stop = 1'b0; signal_valid = 1'b0;
        proposed_direction = 2'b00; proposed_quantity = 16'd0; current_inventory = 16'sd0;
        realized_pnl = 32'sd0; unrealized_pnl = 32'sd0;
        max_order_qty = 16'd5; max_abs_inventory = 16'd10; min_pnl_limit = -32'sd5000;
        repeat (2) @(negedge clk);

        fd = $fopen("sim/risk_vectors.txt", "r");
        if (fd == 0) begin
            $display("[FAIL] Could not open sim/risk_vectors.txt");
            $finish_and_return(1);
        end

        while (!$feof(fd)) begin
            rc = $fscanf(fd, "%d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d\n",
                         v_rst, v_ten, v_est, v_pdir, v_pqty, v_cinv, v_rpnl, v_upnl,
                         v_sval, v_mqty, v_minv, v_plim,
                         v_exp_dir, v_exp_qty, v_exp_app, v_exp_kill, v_exp_stat);
            if (rc == 17) begin
                @(negedge clk);
                rst                = v_rst;
                trading_enable     = v_ten;
                emergency_stop     = v_est;
                proposed_direction = v_pdir;
                proposed_quantity  = v_pqty;
                current_inventory  = v_cinv;
                realized_pnl       = v_rpnl;
                unrealized_pnl     = v_upnl;
                signal_valid       = v_sval;
                max_order_qty      = v_mqty;
                max_abs_inventory  = v_minv;
                min_pnl_limit      = v_plim;
                @(posedge clk);
                #1;
                if (approved_direction === v_exp_dir && approved_quantity === v_exp_qty &&
                    order_approved === v_exp_app && kill_switch === v_exp_kill &&
                    risk_status === v_exp_stat) begin
                    pass_count = pass_count + 1;
                end else begin
                    fail_count = fail_count + 1;
                    $display("[FAIL] got (dir=%0d qty=%0d app=%b kill=%b st=%0d) expected (%0d %0d %b %b %0d)",
                             approved_direction, approved_quantity, order_approved, kill_switch, risk_status,
                             v_exp_dir, v_exp_qty, v_exp_app, v_exp_kill, v_exp_stat);
                end
            end
        end
        $fclose(fd);
        $display("RISK_MANAGER SUMMARY: %0d PASSED, %0d FAILED", pass_count, fail_count);
        if (fail_count != 0) $finish_and_return(1);
        $finish;
    end

endmodule
