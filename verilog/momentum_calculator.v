`timescale 1ns / 1ps

// =============================================================================
// Module: momentum_calculator
// Description:
//   1-cycle pipelined configurable-window Price Momentum calculator.
//   Computes:
//     M_t = P_t - P_{t-k}
//   where P_{t-k} is the mid-price from k VALID observations earlier.
//
// Arithmetic & Control Specification:
//   - Price Input     : 32-bit unsigned (P_t)
//   - Window Input    : 7-bit unsigned window_k (valid range: 1..MAX_WINDOW)
//   - Momentum Output : 33-bit signed (overflow-free for all 32-bit prices)
//   - Invalid Cycles  : valid_in=0 does NOT shift history or increment count
//   - Warmup          : valid_out=0, warmup_pending=1 until k valid prior samples
//   - Window Error    : valid_out=0, window_err=1 if window_k==0 or > MAX_WINDOW
//   - Latency         : 1 clock cycle
//   - Throughput      : 1 result per clock cycle
// =============================================================================

module momentum_calculator #(
    parameter MAX_WINDOW = 64
) (
    input  wire               clk,
    input  wire               rst,            // Synchronous active-high reset
    input  wire               valid_in,
    input  wire        [31:0] price_in,
    input  wire         [6:0] window_k,
    output reg  signed [32:0] momentum_out,
    output reg                valid_out,
    output reg                warmup_pending,
    output reg                window_err
);

    reg [31:0] hist [0:MAX_WINDOW-1];
    reg  [6:0] sample_count;
    integer    i;

    wire window_valid = (window_k >= 7'd1) && (window_k <= MAX_WINDOW);

    always @(posedge clk) begin
        if (rst) begin
            sample_count   <= 7'd0;
            momentum_out   <= 33'sd0;
            valid_out      <= 1'b0;
            warmup_pending <= 1'b0;
            window_err     <= 1'b0;
            for (i = 0; i < MAX_WINDOW; i = i + 1) begin
                hist[i] <= 32'd0;
            end
        end else if (!valid_in) begin
            momentum_out   <= 33'sd0;
            valid_out      <= 1'b0;
            warmup_pending <= 1'b0;
            window_err     <= 1'b0;
        end else if (!window_valid) begin
            momentum_out   <= 33'sd0;
            valid_out      <= 1'b0;
            warmup_pending <= 1'b0;
            window_err     <= 1'b1;
        end else begin
            // Shift valid observation history
            hist[0] <= price_in;
            for (i = 1; i < MAX_WINDOW; i = i + 1) begin
                hist[i] <= hist[i-1];
            end

            if (sample_count < MAX_WINDOW) begin
                sample_count <= sample_count + 7'd1;
            end

            window_err <= 1'b0;
            if (sample_count >= window_k) begin
                momentum_out   <= $signed({1'b0, price_in}) - $signed({1'b0, hist[window_k - 1]});
                valid_out      <= 1'b1;
                warmup_pending <= 1'b0;
            end else begin
                momentum_out   <= 33'sd0;
                valid_out      <= 1'b0;
                warmup_pending <= 1'b1;
            end
        end
    end

endmodule
