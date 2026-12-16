// =====================================================================
// ann_memories.v
// Synchronous-read ROM modules initialized from .mem files using $readmemh.
// Synchronous read allows Vivado to infer Block RAM (BRAM) on Artix-7.
// =====================================================================

module rom_test_images #(
    parameter MEM_FILE = "test_images.mem"
) (
    input  wire        clk,
    input  wire [13:0] addr,   // 16 images * 1024 bytes (padded) = 16,384 entries
    output reg  [7:0]  dout
);
    (* rom_style = "block" *)
    reg [7:0] mem [0:16383];

    integer idx;
    initial begin
        for (idx = 0; idx < 16384; idx = idx + 1)
            mem[idx] = 8'h00;
        $readmemh(MEM_FILE, mem);
    end

    always @(posedge clk) begin
        dout <= mem[addr];
    end
endmodule


module rom_w1 #(
    parameter MEM_FILE = "W1.mem"
) (
    input  wire        clk,
    input  wire [16:0] addr,   // 128 * 784 = 100,352 entries
    output reg  [15:0] dout
);
    (* rom_style = "block" *)
    reg [15:0] mem [0:100351];

    initial begin
        $readmemh(MEM_FILE, mem);
    end

    always @(posedge clk) begin
        dout <= mem[addr];
    end
endmodule


module rom_w2 #(
    parameter MEM_FILE = "W2.mem"
) (
    input  wire        clk,
    input  wire [10:0] addr,   // 10 * 128 = 1,280 entries
    output reg  [15:0] dout
);
    (* rom_style = "block" *)
    reg [15:0] mem [0:1279];

    initial begin
        $readmemh(MEM_FILE, mem);
    end

    always @(posedge clk) begin
        dout <= mem[addr];
    end
endmodule


module rom_b1 #(
    parameter MEM_FILE = "B1.mem"
) (
    input  wire        clk,
    input  wire [6:0]  addr,   // 128 entries
    output reg  [31:0] dout
);
    (* rom_style = "distributed" *)
    reg [31:0] mem [0:127];

    initial begin
        $readmemh(MEM_FILE, mem);
    end

    always @(posedge clk) begin
        dout <= mem[addr];
    end
endmodule


module rom_b2 #(
    parameter MEM_FILE = "B2.mem"
) (
    input  wire        clk,
    input  wire [3:0]  addr,   // 10 entries
    output reg  [31:0] dout
);
    (* rom_style = "distributed" *)
    reg [31:0] mem [0:9];

    initial begin
        $readmemh(MEM_FILE, mem);
    end

    always @(posedge clk) begin
        dout <= mem[addr];
    end
endmodule
