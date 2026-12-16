// =====================================================================
// ann_digit_recognizer.v
// 784 -> 128 (ReLU) -> 10 (Argmax) ANN Inference Engine
// Uses custom 32-bit MAC unit (mac_32bit) wrapping friend's Karatsuba
// 32-bit multiplier. Reads preloaded digits directly from ROM (no UART).
// =====================================================================

module ann_digit_recognizer #(
    parameter IMG_MEM_FILE = "test_images.mem",
    parameter W1_MEM_FILE  = "W1.mem",
    parameter W2_MEM_FILE  = "W2.mem",
    parameter B1_MEM_FILE  = "B1.mem",
    parameter B2_MEM_FILE  = "B2.mem"
) (
    input  wire       clk,
    input  wire       rst,
    input  wire       start,
    input  wire       use_exact,        // 0 = approxkaratsuba32, 1 = exactkaratsuba32
    input  wire [3:0] img_idx,          // Selects one of 16 stored digits
    output reg        busy,
    output reg        done,
    output reg  [3:0] predicted_digit
);

    localparam INPUT_DIM  = 784;
    localparam HIDDEN_DIM = 128;
    localparam OUTPUT_DIM = 10;

    // FSM states
    localparam S_IDLE         = 4'd0;
    localparam S_L1_BIAS_WAIT = 4'd1;
    localparam S_L1_BIAS_LOAD = 4'd2;
    localparam S_L1_READ_WAIT = 4'd3;
    localparam S_L1_MAC_START = 4'd4;
    localparam S_L1_MAC_WAIT  = 4'd5;
    localparam S_L1_ACTIVATE  = 4'd6;
    localparam S_L2_BIAS_WAIT = 4'd7;
    localparam S_L2_BIAS_LOAD = 4'd8;
    localparam S_L2_READ_WAIT = 4'd9;
    localparam S_L2_MAC_START = 4'd10;
    localparam S_L2_MAC_WAIT  = 4'd11;
    localparam S_L2_ARGMAX    = 4'd12;

    reg [3:0]  state;
    reg [3:0]  latched_img_idx;
    reg [7:0]  neuron_idx;
    reg [9:0]  input_idx;

    // ROM interfaces
    reg  [13:0] img_addr;
    wire [7:0]  img_data;

    reg  [16:0] w1_addr;
    wire [15:0] w1_data;

    reg  [10:0] w2_addr;
    wire [15:0] w2_data;

    reg  [6:0]  b1_addr;
    wire [31:0] b1_data;

    reg  [3:0]  b2_addr;
    wire [31:0] b2_data;

    rom_test_images #(.MEM_FILE(IMG_MEM_FILE)) u_rom_img (
        .clk  (clk),
        .addr (img_addr),
        .dout (img_data)
    );

    rom_w1 #(.MEM_FILE(W1_MEM_FILE)) u_rom_w1 (
        .clk  (clk),
        .addr (w1_addr),
        .dout (w1_data)
    );

    rom_w2 #(.MEM_FILE(W2_MEM_FILE)) u_rom_w2 (
        .clk  (clk),
        .addr (w2_addr),
        .dout (w2_data)
    );

    rom_b1 #(.MEM_FILE(B1_MEM_FILE)) u_rom_b1 (
        .clk  (clk),
        .addr (b1_addr),
        .dout (b1_data)
    );

    rom_b2 #(.MEM_FILE(B2_MEM_FILE)) u_rom_b2 (
        .clk  (clk),
        .addr (b2_addr),
        .dout (b2_data)
    );

    // Hidden layer activation buffer (128 x 32-bit signed Q16.16)
    (* ram_style = "distributed" *)
    reg signed [31:0] hidden_act [0:127];
    reg        [6:0]  h_rd_addr;
    reg signed [31:0] h_rd_data;

    always @(posedge clk) begin
        h_rd_data <= hidden_act[h_rd_addr];
    end

    // Custom 32-bit MAC interface
    reg                mac_load_bias;
    reg                mac_start;
    reg  signed [31:0] mac_a_in;
    reg  signed [31:0] mac_b_in;
    reg  signed [63:0] mac_bias_in;
    wire               mac_busy;
    wire               mac_done;
    wire signed [63:0] mac_acc_out;

    mac_32bit #(.MULT_WAIT_CYCLES(4)) u_mac (
        .clk       (clk),
        .rst       (rst),
        .use_exact (use_exact),
        .load_bias (mac_load_bias),
        .mac_start (mac_start),
        .a_in      (mac_a_in),
        .b_in      (mac_b_in),
        .bias_in   (mac_bias_in),
        .mac_busy  (mac_busy),
        .mac_done  (mac_done),
        .acc_out   (mac_acc_out)
    );

    // Argmax tracking
    reg signed [63:0] best_score;
    reg        [3:0]  best_digit;

    // Image slot base address: each of the 16 images is stored in a 1024-byte slot
    // (addr = {latched_img_idx, pixel_idx}), giving an exact power-of-2 16K ROM.

    // Helper combinational ReLU + Q32.32 -> Q16.16 saturation
    reg signed [31:0] relu_q16;
    always @(*) begin
        if (mac_acc_out[63]) begin
            relu_q16 = 32'sd0;
        end else if (|mac_acc_out[62:47]) begin
            relu_q16 = 32'sh7FFF_FFFF;
        end else begin
            relu_q16 = mac_acc_out[47:16];
        end
    end

    always @(posedge clk) begin
        if (rst) begin
            state           <= S_IDLE;
            latched_img_idx <= 4'd0;
            neuron_idx      <= 8'd0;
            input_idx       <= 10'd0;
            img_addr        <= 14'd0;
            w1_addr         <= 17'd0;
            w2_addr         <= 11'd0;
            b1_addr         <= 7'd0;
            b2_addr         <= 4'd0;
            h_rd_addr       <= 7'd0;
            mac_load_bias   <= 1'b0;
            mac_start       <= 1'b0;
            mac_a_in        <= 32'sd0;
            mac_b_in        <= 32'sd0;
            mac_bias_in     <= 64'sd0;
            best_score      <= 64'sd0;
            best_digit      <= 4'd0;
            busy            <= 1'b0;
            done            <= 1'b0;
            predicted_digit <= 4'd0;
        end else begin
            mac_load_bias <= 1'b0;
            mac_start     <= 1'b0;

            case (state)
                S_IDLE: begin
                    if (start) begin
                        latched_img_idx <= img_idx;
                        busy            <= 1'b1;
                        done            <= 1'b0;
                        neuron_idx      <= 8'd0;
                        input_idx       <= 10'd0;
                        b1_addr         <= 7'd0;
                        w1_addr         <= 17'd0;
                        state           <= S_L1_BIAS_WAIT;
                    end
                end

                // ---------------- LAYER 1: 784 -> 128 (ReLU) ----------------
                S_L1_BIAS_WAIT: begin
                    state <= S_L1_BIAS_LOAD;
                end

                S_L1_BIAS_LOAD: begin
                    // Bias is Q15.16 -> shift left 16 to align with Q32.32 accumulator
                    mac_bias_in   <= {{16{b1_data[31]}}, b1_data, 16'b0};
                    mac_load_bias <= 1'b1;
                    input_idx     <= 10'd0;
                    img_addr      <= {latched_img_idx, 10'd0};
                    state         <= S_L1_READ_WAIT;
                end

                S_L1_READ_WAIT: begin
                    state <= S_L1_MAC_START;
                end

                S_L1_MAC_START: begin
                    // Pixel uint8 (0..255) -> Q16.16 via px*257 = {16'b0, px, px}
                    mac_a_in  <= {16'b0, img_data, img_data};
                    // Weight Q1.15 -> Q16.16 via sign-extend + shift left 1
                    mac_b_in  <= {{15{w1_data[15]}}, w1_data, 1'b0};
                    mac_start <= 1'b1;
                    state     <= S_L1_MAC_WAIT;
                end

                S_L1_MAC_WAIT: begin
                    if (mac_done) begin
                        w1_addr <= w1_addr + 17'd1;
                        if (input_idx == (INPUT_DIM - 1)) begin
                            state <= S_L1_ACTIVATE;
                        end else begin
                            input_idx <= input_idx + 10'd1;
                            img_addr  <= img_addr + 14'd1;
                            state     <= S_L1_READ_WAIT;
                        end
                    end
                end

                S_L1_ACTIVATE: begin
                    hidden_act[neuron_idx[6:0]] <= relu_q16;
                    if (neuron_idx == (HIDDEN_DIM - 1)) begin
                        neuron_idx <= 8'd0;
                        b2_addr    <= 4'd0;
                        w2_addr    <= 11'd0;
                        best_score <= 64'sh8000_0000_0000_0000;
                        best_digit <= 4'd0;
                        state      <= S_L2_BIAS_WAIT;
                    end else begin
                        neuron_idx <= neuron_idx + 8'd1;
                        b1_addr    <= neuron_idx[6:0] + 7'd1;
                        state      <= S_L1_BIAS_WAIT;
                    end
                end

                // ---------------- LAYER 2: 128 -> 10 (Argmax) ----------------
                S_L2_BIAS_WAIT: begin
                    state <= S_L2_BIAS_LOAD;
                end

                S_L2_BIAS_LOAD: begin
                    mac_bias_in   <= {{16{b2_data[31]}}, b2_data, 16'b0};
                    mac_load_bias <= 1'b1;
                    input_idx     <= 10'd0;
                    h_rd_addr     <= 7'd0;
                    state         <= S_L2_READ_WAIT;
                end

                S_L2_READ_WAIT: begin
                    state <= S_L2_MAC_START;
                end

                S_L2_MAC_START: begin
                    mac_a_in  <= h_rd_data;
                    mac_b_in  <= {{15{w2_data[15]}}, w2_data, 1'b0};
                    mac_start <= 1'b1;
                    state     <= S_L2_MAC_WAIT;
                end

                S_L2_MAC_WAIT: begin
                    if (mac_done) begin
                        w2_addr <= w2_addr + 11'd1;
                        if (input_idx == (HIDDEN_DIM - 1)) begin
                            state <= S_L2_ARGMAX;
                        end else begin
                            input_idx <= input_idx + 10'd1;
                            h_rd_addr <= h_rd_addr + 7'd1;
                            state     <= S_L2_READ_WAIT;
                        end
                    end
                end

                S_L2_ARGMAX: begin
                    if ((neuron_idx == 8'd0) || ($signed(mac_acc_out) > $signed(best_score))) begin
                        best_score <= mac_acc_out;
                        best_digit <= neuron_idx[3:0];
                    end

                    if (neuron_idx == (OUTPUT_DIM - 1)) begin
                        if ((neuron_idx == 8'd0) || ($signed(mac_acc_out) > $signed(best_score))) begin
                            predicted_digit <= neuron_idx[3:0];
                        end else begin
                            predicted_digit <= best_digit;
                        end
                        busy  <= 1'b0;
                        done  <= 1'b1;
                        state <= S_IDLE;
                    end else begin
                        neuron_idx <= neuron_idx + 8'd1;
                        b2_addr    <= neuron_idx[3:0] + 4'd1;
                        state      <= S_L2_BIAS_WAIT;
                    end
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
