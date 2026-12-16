// =====================================================================
// mac_32bit.v
// Signed 32-bit Multiply-Accumulate (MAC) unit wrapping the friend's
// unsigned 32x32 Karatsuba multipliers (approxkaratsuba32 / exactkaratsuba32).
//
// Arithmetic format:
//   a_in, b_in : signed Q16.16 (32-bit)
//   acc_out    : signed Q32.32 (64-bit)
//
// Timing:
//   Holds registered magnitude operands steady for MULT_WAIT_CYCLES (4)
//   clock cycles (40 ns at 100 MHz) so the purely combinational 32-bit
//   Karatsuba CSA multiplier meets timing cleanly on Artix-7 FPGA.
// =====================================================================

module mac_32bit #(
    parameter MULT_WAIT_CYCLES = 4
) (
    input  wire               clk,
    input  wire               rst,
    input  wire               use_exact,   // 0 = approxkaratsuba32, 1 = exactkaratsuba32
    input  wire               load_bias,   // 1-cycle pulse to preload accumulator with bias_in
    input  wire               mac_start,   // 1-cycle pulse to start acc <= acc + (a_in * b_in)
    input  wire signed [31:0] a_in,        // Signed Q16.16
    input  wire signed [31:0] b_in,        // Signed Q16.16
    input  wire signed [63:0] bias_in,     // Signed Q32.32
    output wire               mac_busy,
    output reg                mac_done,
    output reg  signed [63:0] acc_out
);

    localparam ST_IDLE  = 2'd0;
    localparam ST_WAIT  = 2'd1;
    localparam ST_ACCUM = 2'd2;

    reg [1:0]  state;
    reg [2:0]  wait_cnt;

    // Registered sign-magnitude operands (stable during ST_WAIT for multicycle path)
    reg [31:0] op_a_mag;
    reg [31:0] op_b_mag;
    reg        prod_neg;
    reg [63:0] prod_mag_reg;

    wire [63:0] approx_res;
    wire [63:0] exact_res;

    (* DONT_TOUCH = "yes" *)
    approxkaratsuba32 u_approx_mult (
        .a      (op_a_mag),
        .b      (op_b_mag),
        .result (approx_res)
    );

    (* DONT_TOUCH = "yes" *)
    exactkaratsuba32 u_exact_mult (
        .a      (op_a_mag),
        .b      (op_b_mag),
        .result (exact_res)
    );

    wire [63:0] selected_mag = use_exact ? exact_res : approx_res;
    wire signed [63:0] signed_prod = prod_neg ? (~prod_mag_reg + 64'd1) : prod_mag_reg;

    assign mac_busy = (state != ST_IDLE);

    always @(posedge clk) begin
        if (rst) begin
            state        <= ST_IDLE;
            wait_cnt     <= 3'd0;
            op_a_mag     <= 32'd0;
            op_b_mag     <= 32'd0;
            prod_neg     <= 1'b0;
            prod_mag_reg <= 64'd0;
            acc_out      <= 64'sd0;
            mac_done     <= 1'b0;
        end else begin
            mac_done <= 1'b0;

            case (state)
                ST_IDLE: begin
                    if (load_bias) begin
                        acc_out <= bias_in;
                    end else if (mac_start) begin
                        // Convert two's complement signed inputs to unsigned magnitude
                        op_a_mag <= a_in[31] ? (~a_in + 32'd1) : a_in;
                        op_b_mag <= b_in[31] ? (~b_in + 32'd1) : b_in;
                        prod_neg <= a_in[31] ^ b_in[31];
                        wait_cnt <= 3'd0;
                        state    <= ST_WAIT;
                    end
                end

                ST_WAIT: begin
                    if (wait_cnt == (MULT_WAIT_CYCLES - 1)) begin
                        prod_mag_reg <= selected_mag;
                        state        <= ST_ACCUM;
                    end else begin
                        wait_cnt <= wait_cnt + 3'd1;
                    end
                end

                ST_ACCUM: begin
                    acc_out  <= acc_out + signed_prod;
                    mac_done <= 1'b1;
                    state    <= ST_IDLE;
                end

                default: state <= ST_IDLE;
            endcase
        end
    end

endmodule
