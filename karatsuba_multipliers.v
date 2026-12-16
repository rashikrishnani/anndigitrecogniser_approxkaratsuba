// =====================================================================
// Friend's 32-bit Karatsuba Multipliers (Approximate & Exact)
// Preserved as provided for integration into the ANN MAC unit.
// =====================================================================

module approxkaratsuba32 (
    input  [31:0] a,
    input  [31:0] b,
    output [63:0] result
);

wire [15:0] a_low  = a[15:0];
wire [15:0] a_high = a[31:16];
wire [15:0] b_low  = b[15:0];
wire [15:0] b_high = b[31:16];

wire [31:0] z0;
wire [31:0] z2;

approxmul16_k4 m0 (
    .a(a_low),
    .b(b_low),
    .c(z0)
);

exactmul16 m2 (
    .a(a_high),
    .b(b_high),
    .c(z2)
);

wire [16:0] sum_a;
wire [16:0] sum_b;

assign sum_a = {1'b0,a_low} + {1'b0,a_high};
assign sum_b = {1'b0,b_low} + {1'b0,b_high};

wire [33:0] z1;

approxmul17_k4 m1 (
    .a(sum_a),
    .b(sum_b),
    .c(z1)
);

wire [33:0] z0_ext = {2'b00,z0};
wire [33:0] z2_ext = {2'b00,z2};

wire signed [34:0] cross;

assign cross =
      $signed({1'b0,z1})
    - $signed({1'b0,z0_ext})
    - $signed({1'b0,z2_ext});

wire signed [64:0] temp;

assign temp =
      $signed({1'b0,z2,32'b0})
    + ($signed({{30{cross[34]}},cross}) <<< 16)
    + $signed({33'b0,z0});

assign result = temp[63:0];

endmodule


// =====================================================================
// csa_reduce: carry-save reduction of NUM_TERMS terms (TERM_W bits each)
// =====================================================================
module csa_reduce #(
    parameter TERM_W    = 8,
    parameter NUM_TERMS = 16
) (
    input  [NUM_TERMS*TERM_W-1:0] terms,
    output [TERM_W-1:0] s_out,
    output [TERM_W-1:0] c_out
);

generate
    if (NUM_TERMS == 1) begin : one_term

        assign s_out = terms[TERM_W-1:0];
        assign c_out = {TERM_W{1'b0}};

    end else if (NUM_TERMS == 2) begin : two_terms

        assign s_out = terms[TERM_W-1:0];
        assign c_out = terms[2*TERM_W-1:TERM_W];

    end else begin : reduce_layer

        localparam G  = NUM_TERMS / 3;
        localparam R  = NUM_TERMS % 3;
        localparam N2 = 2*G + R;

        wire [N2*TERM_W-1:0] next_terms;

        genvar g, j;

        for (g = 0; g < G; g = g + 1) begin : csa
            wire [TERM_W-1:0] x = terms[(3*g)*TERM_W   +: TERM_W];
            wire [TERM_W-1:0] y = terms[(3*g+1)*TERM_W +: TERM_W];
            wire [TERM_W-1:0] z = terms[(3*g+2)*TERM_W +: TERM_W];

            wire [TERM_W-1:0] s  = x ^ y ^ z;
            wire [TERM_W-1:0] cy = (x & y) | (x & z) | (y & z);

            assign next_terms[(2*g)*TERM_W   +: TERM_W] = s;
            assign next_terms[(2*g+1)*TERM_W +: TERM_W] = {cy[TERM_W-2:0], 1'b0};
        end

        for (j = 0; j < R; j = j + 1) begin : passthru
            assign next_terms[(2*G+j)*TERM_W +: TERM_W] =
                   terms[(3*G+j)*TERM_W +: TERM_W];
        end

        csa_reduce #(
            .TERM_W(TERM_W),
            .NUM_TERMS(N2)
        ) next_layer (
            .terms(next_terms),
            .s_out(s_out),
            .c_out(c_out)
        );

    end
endgenerate

endmodule


// =====================================================================
// csa_tree_sum: carry-save tree + ONE final carry-propagate adder.
// =====================================================================
module csa_tree_sum #(
    parameter TERM_W    = 8,
    parameter NUM_TERMS = 16
) (
    input  [NUM_TERMS*TERM_W-1:0] terms,
    output [TERM_W-1:0] sum
);

wire [TERM_W-1:0] s_vec;
wire [TERM_W-1:0] c_vec;

csa_reduce #(
    .TERM_W(TERM_W),
    .NUM_TERMS(NUM_TERMS)
) reduce (
    .terms(terms),
    .s_out(s_vec),
    .c_out(c_vec)
);

assign sum = s_vec + c_vec;

endmodule


// ---------------------------------------------------------------
// 16x16 multiplier, bottom K=4 output bits OR-approximated.
// ---------------------------------------------------------------
module approxmul16_k4 #(
    parameter K = 4
) (
    input  [15:0] a,
    input  [15:0] b,
    output [31:0] c
);

genvar i;

generate
    for (i = 0; i < K; i = i + 1) begin : approx_bits
        assign c[i] = a[i] | b[i];
    end
endgenerate

localparam RW = 32 - K;

wire [RW-1:0] pp [0:15];

genvar r, cc;

generate
    for (r = 0; r < 16; r = r + 1) begin : pp_rows

        wire [15:0] row_bits;

        for (cc = 0; cc < 16; cc = cc + 1) begin : pp_cols

            if ((r + cc) >= K)
                assign row_bits[cc] = a[r] & b[cc];
            else
                assign row_bits[cc] = 1'b0;

        end

        wire [31:0] pp_full = ({16'b0, row_bits}) << r;

        assign pp[r] = pp_full[31:K];

    end
endgenerate

wire [16*RW-1:0] pp_flat;

generate
    genvar f;

    for (f = 0; f < 16; f = f + 1) begin : flatten
        assign pp_flat[f*RW +: RW] = pp[f];
    end
endgenerate

csa_tree_sum #(
    .TERM_W(RW),
    .NUM_TERMS(16)
) sum_tree (
    .terms(pp_flat),
    .sum(c[31:K])
);

endmodule


// ---------------------------------------------------------------
// 17x17 multiplier, bottom K=4 output bits OR-approximated.
// ---------------------------------------------------------------
module approxmul17_k4 #(
    parameter K = 4
) (
    input  [16:0] a,
    input  [16:0] b,
    output [33:0] c
);

genvar i;

generate
    for (i = 0; i < K; i = i + 1) begin : approx_bits
        assign c[i] = a[i] | b[i];
    end
endgenerate

localparam RW = 34 - K;

wire [RW-1:0] pp [0:16];

genvar r, cc;

generate
    for (r = 0; r < 17; r = r + 1) begin : pp_rows

        wire [16:0] row_bits;

        for (cc = 0; cc < 17; cc = cc + 1) begin : pp_cols

            if ((r + cc) >= K)
                assign row_bits[cc] = a[r] & b[cc];
            else
                assign row_bits[cc] = 1'b0;

        end

        wire [33:0] pp_full = ({17'b0, row_bits}) << r;

        assign pp[r] = pp_full[33:K];

    end
endgenerate

wire [17*RW-1:0] pp_flat;

generate
    genvar f;

    for (f = 0; f < 17; f = f + 1) begin : flatten
        assign pp_flat[f*RW +: RW] = pp[f];
    end
endgenerate

csa_tree_sum #(
    .TERM_W(RW),
    .NUM_TERMS(17)
) sum_tree (
    .terms(pp_flat),
    .sum(c[33:K])
);

endmodule


// ---------------------------------------------------------------
// 16x16 exact multiplier -- carry-save tree, no approximation.
// ---------------------------------------------------------------
module exactmul16 (
    input  [15:0] a,
    input  [15:0] b,
    output [31:0] c
);

wire [31:0] pp [0:15];

genvar r, cc;

generate
    for (r = 0; r < 16; r = r + 1) begin : pp_rows

        wire [15:0] row_bits;

        for (cc = 0; cc < 16; cc = cc + 1) begin : pp_cols
            assign row_bits[cc] = a[r] & b[cc];
        end

        assign pp[r] = ({16'b0, row_bits}) << r;

    end
endgenerate

wire [16*32-1:0] pp_flat;

generate
    genvar f;

    for (f = 0; f < 16; f = f + 1) begin : flatten
        assign pp_flat[f*32 +: 32] = pp[f];
    end
endgenerate

csa_tree_sum #(
    .TERM_W(32),
    .NUM_TERMS(16)
) sum_tree (
    .terms(pp_flat),
    .sum(c)
);

endmodule


// ---------------------------------------------------------------
// EXACT 32x32 KARATSUBA MULTIPLIER
// ---------------------------------------------------------------
module exactkaratsuba32 (
    input  [31:0] a,
    input  [31:0] b,
    output [63:0] result
);

wire [15:0] a_low  = a[15:0];
wire [15:0] a_high = a[31:16];

wire [15:0] b_low  = b[15:0];
wire [15:0] b_high = b[31:16];

wire [31:0] z0;
wire [31:0] z2;

exactmul16 m0 (
    .a(a_low),
    .b(b_low),
    .c(z0)
);

exactmul16 m2 (
    .a(a_high),
    .b(b_high),
    .c(z2)
);

wire [16:0] sum_a;
wire [16:0] sum_b;

assign sum_a = {1'b0,a_low} + {1'b0,a_high};
assign sum_b = {1'b0,b_low} + {1'b0,b_high};

wire [33:0] z1;

exactmul17 m1 (
    .a(sum_a),
    .b(sum_b),
    .c(z1)
);

wire [33:0] z0_ext = {2'b00,z0};
wire [33:0] z2_ext = {2'b00,z2};

wire signed [34:0] cross;

assign cross =
      $signed({1'b0,z1})
    - $signed({1'b0,z0_ext})
    - $signed({1'b0,z2_ext});

wire signed [64:0] temp;

assign temp =
      $signed({1'b0,z2,32'b0})
    + ($signed({{30{cross[34]}},cross}) <<< 16)
    + $signed({33'b0,z0});

assign result = temp[63:0];

endmodule


// ---------------------------------------------------------------
// 17x17 EXACT MULTIPLIER -- carry-save tree, no approximation.
// ---------------------------------------------------------------
module exactmul17 (
    input  [16:0] a,
    input  [16:0] b,
    output [33:0] c
);

wire [33:0] pp [0:16];

genvar r, cc;

generate
    for (r = 0; r < 17; r = r + 1) begin : pp_rows

        wire [16:0] row_bits;

        for (cc = 0; cc < 17; cc = cc + 1) begin : pp_cols
            assign row_bits[cc] = a[r] & b[cc];
        end

        assign pp[r] = ({17'b0, row_bits}) << r;

    end
endgenerate

wire [17*34-1:0] pp_flat;

generate
    genvar f;

    for (f = 0; f < 17; f = f + 1) begin : flatten
        assign pp_flat[f*34 +: 34] = pp[f];
    end
endgenerate

csa_tree_sum #(
    .TERM_W(34),
    .NUM_TERMS(17)
) sum_tree (
    .terms(pp_flat),
    .sum(c)
);

endmodule
