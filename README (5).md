# Handwritten Digit Recognizer ANN on FPGA with a 32-bit Approximate Karatsuba MAC

**DSP Hardware Project** · Digilent Nexys 4 DDR (Artix-7 `xc7a100tcsg324-1`) · Verilog / Vivado / Python

A fully on-chip MNIST digit classifier (784 → 128 → 10) written in Verilog. Its multiply-accumulate (MAC) unit is built around a **32×32 approximate Karatsuba multiplier** that uses carry-save adder (CSA) trees. Exact and approximate Karatsuba multipliers sit side by side in the design, and the `use_exact` input selects which one runs, so accuracy, delay and area can be compared on the same network.

Weights, biases and 16 test images live in FPGA Block RAM and are loaded from `.mem` files. No UART, processor or external memory is needed. The predicted digit is shown on the board's seven-segment display.

**Authors:** Rashi Krishnani (202404018) and Diya Pitroda (202404009)

---

## Objectives

1. Run ANN inference on pre-trained weights and biases stored in BRAM.
2. Reduce hardware resource use and delay through approximate multiplication.
3. Compare approximate and exact Karatsuba multipliers on resource utilization, critical-path delay and recognition behaviour.
4. Evaluate approximate arithmetic for low-power, resource-constrained edge-AI applications.

---

## ANN model

A feedforward multilayer perceptron trained in TensorFlow/Keras on MNIST (60,000 training and 10,000 test images, 28×28 grayscale).

| Layer | Type | Size | Parameters |
|---|---|---|---|
| Input | Flatten, pixels scaled to [0, 1] | 784 | – |
| Hidden | Dense, ReLU | 128 | 784 × 128 + 128 = 100,480 |
| Output | Dense, softmax (argmax in hardware) | 10 | 128 × 10 + 10 = 1,290 |
| **Total** | | | **101,770** |

One inference needs **101,632 MAC operations** (128 × 784 + 10 × 128). Instantiating a multiplier per neuron would exceed practical LUT limits, so one shared MAC is time-multiplexed across every neuron in both layers.

---

## Architecture

```
          ┌──────────────────────── ann_digit_recognizer ────────────────────────┐
 start ──▶│  FSM (784→128 ReLU, 128→10, argmax)                                  │
 img_idx ▶│     │ addresses            ┌────────── mac_32bit ───────────┐         │──▶ predicted_digit
 use_exact▶│    ▼                     │ sign-magnitude → Karatsuba mult │         │──▶ busy / done
          │  ROMs: images, W1, W2,    │ (approx or exact) → 64-bit acc  │         │
          │        B1, B2             └─────────────────────────────────┘         │
          └───────────────────────────────────────────────────────────────────────┘
                         wrapped by nexys4ddr_ann_top.v (clock, reset, 7-segment, LEDs)
```

### Multiplier design

Each 32-bit operand is split into 16-bit halves. Karatsuba computes the product with three half-width multiplications instead of four:

```
A×B = M1·2^32 + (M3 − M1 − M2)·2^16 + M2
M1 = AH×BH,   M2 = AL×BL,   M3 = (AH+AL)×(BH+BL)
```

| Sub-product | Verilog name | Size | Exact version | Approximate version |
|---|---|---|---|---|
| M2 (low) | `m0` | 16×16 | `exactmul16` | `approxmul16_k4` |
| M1 (high) | `m2` | 16×16 | `exactmul16` | `exactmul16` (kept exact) |
| M3 (cross) | `m1` | 17×17 | `exactmul17` | `approxmul17_k4` |

- The **high-half product stays exact**, so the most significant bits are preserved.
- In the approximate low-half and cross-term multipliers (K = 4), the partial products in the 4 least significant columns are not generated. The 4 low output bits are the bitwise OR of the operand bits at those positions.
- Every sub-multiplier reduces its partial products with a **carry-save tree of 3:2 compressors**, followed by a single carry-propagate adder.
- Both multipliers are built from LUTs and use no DSP48 blocks.

### Fixed-point formats

| Quantity | Format | Handling |
|---|---|---|
| Pixels | uint8 (0–255) | Multiplied by 257 → Q16.16 (`{16'b0, px, px}`), so values span about 0 to 1 |
| Weights | Q1.15, signed 16-bit | Sign-extended and shifted left 1 bit → Q16.16 (16-bit storage halves BRAM use) |
| Biases | Q15.16, signed 32-bit | Shifted left 16 bits and preloaded into the accumulator |
| Hidden activations | Q16.16, signed 32-bit | ReLU, with saturation to the maximum positive value |
| Accumulator | Q32.32, signed 64-bit | |

Because the Karatsuba modules take unsigned inputs, the MAC wrapper converts each operand to its magnitude (two's complement), multiplies, restores the sign, and adds the signed product to the 64-bit accumulator.

### Timing closure

The 32-bit Karatsuba CSA tree plus the 65-bit recombination adder forms a long combinational path (about 18.1–19.2 ns in LUT logic), which would violate setup timing in a single 10 ns cycle at 100 MHz. To avoid lowering the clock or adding a second clock domain, `mac_32bit` holds the multiplier inputs steady for **4 clock cycles (40 ns)** before latching the product (`MULT_WAIT_CYCLES = 4`).

---

## Repository layout

| File | Purpose |
|---|---|
| `export_ann_fpga.py` | Trains the ANN, quantizes weights/biases, exports `.mem` files, and checks the fixed-point arithmetic in NumPy |
| `karatsuba_multipliers.v` | `approxkaratsuba32`, `exactkaratsuba32`, 16/17-bit exact and approximate multipliers, CSA tree modules |
| `mac_32bit.v` | Signed MAC wrapper with the 4-cycle multicycle hold |
| `ann_memories.v` | Five synchronous ROMs initialized with `$readmemh`, inferred as BRAM |
| `ann_digit_recognizer.v` | ANN controller FSM: layer 1, ReLU, layer 2, argmax |
| `nexys4ddr_ann_top.v` | Top-level wrapper for the Nexys 4 DDR (clock, reset, seven-segment display, status LEDs) |
| `nexys4ddr_ann.xdc` | Pin constraints for the board |
| `fpga_mem/` | Generated `W1.mem`, `W2.mem`, `B1.mem`, `B2.mem`, `test_images.mem` |
| `docs/` | Project report and the IEEE-format approximate Karatsuba multiplier paper |

### Memory files

| File | Contents | Entries |
|---|---|---|
| `W1.mem` | Layer-1 weights, neuron-major, 16-bit | 128 × 784 = 100,352 |
| `W2.mem` | Layer-2 weights, 16-bit | 10 × 128 = 1,280 |
| `B1.mem` | Layer-1 biases, 32-bit | 128 |
| `B2.mem` | Layer-2 biases, 32-bit | 10 |
| `test_images.mem` | 16 MNIST test images, each padded to 1,024 bytes | 16,384 |

The 16 stored images are the first correctly classified test sample for each digit 0–9, followed by MNIST test images 0–5. Image *n* for *n* ≤ 9 is therefore the digit *n*, which makes the demo easy to check by eye.

---

## How to run

### 1. Generate the memory files

```bash
pip install numpy tensorflow
python export_ann_fpga.py
```

The script trains for 10 epochs, prints the float test accuracy, writes the five `.mem` files to `fpga_mem/`, and prints a table comparing the float prediction with the bit-accurate fixed-point prediction for each stored image.

### 2. Build in Vivado

1. Add all `.v` files, `nexys4ddr_ann.xdc` and every `.mem` file from `fpga_mem/` as design sources.
2. Set `nexys4ddr_ann_top` as the top module and target `xc7a100tcsg324-1`.
3. Run synthesis, implementation and bitstream generation, then program the Nexys 4 DDR.

### 3. `ann_digit_recognizer` ports

| Port | Dir | Description |
|---|---|---|
| `clk` | in | 100 MHz system clock |
| `rst` | in | Synchronous reset |
| `start` | in | Pulse to begin inference |
| `use_exact` | in | `0` = approximate Karatsuba, `1` = exact Karatsuba |
| `img_idx[3:0]` | in | Selects one of the 16 stored images (switches `SW[3:0]` on the board) |
| `busy` | out | High while inference is running |
| `done` | out | High when `predicted_digit` is valid |
| `predicted_digit[3:0]` | out | Classified digit (0–9), shown on the seven-segment display |

Exact pin assignments for `start`, `rst` and `use_exact` are in `nexys4ddr_ann.xdc`.

---

## Results

Implemented in Vivado on the Nexys 4 DDR (`xc7a100tcsg324-1`). The figures below compare the two 32-bit multipliers on the worst setup path.

### Timing

| Parameter (worst setup path) | Approximate | Exact |
|---|---|---|
| Total delay | **18.092 ns** | 19.219 ns |
| Logic delay | 6.300 ns (34.8 %) | 6.325 ns (32.9 %) |
| Net (routing) delay | 11.792 ns (65.2 %) | 12.894 ns (67.1 %) |
| Max multiplier frequency (Fmax) | **55.27 MHz** | 52.03 MHz |

The approximate multiplier cuts critical-path delay by 1.127 ns (**5.86 %**).

### Resource utilization

| Multiplier | Slice LUTs | Registers | DSP48 |
|---|---|---|---|
| Approximate | **1,173** | 0 | 0 |
| Exact | 1,209 | 0 | 0 |

The approximate multiplier saves 36 LUTs (**2.98 %**) by removing the partial products in the 4 lowest columns of `z0` and `z1`.

### Inference latency (derived from the FSM)

Each MAC takes about 9 clock cycles (ROM read wait, operand issue, 4-cycle multiplier hold, accumulate, handshake). With 101,632 MACs per image, one inference takes about 0.92 million cycles, which is **roughly 9 ms at 100 MHz**. This is a figure derived from the controller's state machine, not a measured value.

### Standalone multiplier study (32×32, Spartan-7 XC7S50)

The accompanying IEEE-format paper evaluates the multiplier in isolation against exact Wallace and Karatsuba baselines:

| Design | Delay (ns) | LUTs |
|---|---|---|
| Exact Wallace, RCA | 21.402 | 1366 |
| Exact Karatsuba, RCA | 25.726 | 1683 |
| Exact Karatsuba, CSA | 16.009 | 1209 |
| **Proposed approximate Karatsuba (CSA)** | **15.978** | **1164** |

That design has 25.3 % lower delay and 14.8 % fewer LUTs than the exact Wallace/RCA multiplier. Most of the speed-up comes from the carry-save tree rather than the approximation itself. In an image-sharpening test it gave a PSNR of 31.1 dB against the exact output.

---

## Applications

- **Bank cheque processing:** reading handwritten numeric fields such as cheque numbers and amounts on low-power edge hardware.
- **Automated form digitization:** extracting account numbers, postal codes and invoice totals in standalone document-scanning terminals.

## Future work

- **Digits to alphabets:** extend the output layer and training data (for example EMNIST) to 26 or 52 letter classes for full alphanumeric recognition.
- **E-signature verification:** adapt the network and fixed-point MAC datapath to analyze handwritten stroke patterns.

## Notes and limitations

- A single shared MAC makes inference sequential, which keeps area small at the cost of speed.
- Only 16 test images are stored on-chip. Using other images means regenerating `test_images.mem`.
- The 5.86 % delay gain and 2.98 % LUT saving on the ANN's multiplier are modest because only the 4 lowest output bits of two sub-products are approximated. Increasing K would trade accuracy for more area and delay savings.

## Acknowledgements

The multiplier architecture builds on the approximate Karatsuba design of R. Jain and N. Pandey (*AEU – Int. J. Electron. Commun.*, vol. 130, 2021), extended here with carry-save reduction trees.
