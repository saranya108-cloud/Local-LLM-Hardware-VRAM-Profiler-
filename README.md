# VRAM Calc & Local LLM Profiler

A lightweight, interactive web application for AI engineers, developers, and home lab enthusiasts hosting local open-source models. Quickly estimate VRAM requirements, context overhead, memory bandwidth bottlenecks, and hardware compatibility before downloading model weights.

---

## 🎯 Features

* **Model & Quantization Configuration:** Select target model parameters (3B to 70B, or custom 0.5B–1000B) and precision levels (FP16, Q8_0, Q4_K_M, EXL2, etc.).
* **Dynamic VRAM Allocation Breakdown:** Real-time calculation and visualization of memory distribution across three key zones:
  * **Model Weights:** Static memory required to load parameters.
  * **KV Cache:** Context-dependent memory required for attention key-value states.
  * **CUDA / Runtime Overhead:** Baseline framework memory buffers.
* **Backend Profiles:** Generic, llama.cpp, Ollama, MLX, ExLlamaV2, and vLLM. A backend limits which quantization formats are offered and whether the CPU-offload estimate is shown; it never changes the weight, KV, or overhead formulas.
* **System Memory Profile:** Choose the bandwidth used for weights that spill out of device memory — Generic DDR (60 GB/s) or a custom GB/s value.
* **Hardware Preset Matching:** Instant pass/fail analysis across popular GPUs and unified memory setups (NVIDIA RTX series, A100/H100, NVIDIA DGX Spark, Acer Veriton GN100 / NVIDIA GB10, and Apple Silicon M-series).
* **Bandwidth-Model Decode Estimate:** A conditional estimate of decode speed from assumed weight traffic and memory bandwidth.
* **Actionable Recommendations:** Automated suggestions when VRAM overflows (e.g., lower quantization, KV cache quantization, context reduction, enabling Flash Attention, and host weight-spill ratios).

---

## 🚀 Quick Start

```bash
npm install
npm test         # regression suite
npm run dev      # http://localhost:5173
npm run build    # production bundle in dist/
```

State, the recommendation engine, charts, and UI live in [`src/App.jsx`](src/App.jsx).
The calculation engine is [`src/calculations.js`](src/calculations.js). Hardware,
model, quantization, KV precision, context-step, system-memory, safety-margin, and
backend catalogs live in [`src/data/`](src/data/).
[`src/assumptions.js`](src/assumptions.js) resolves the selected memory, margin,
and backend profiles into plain numbers before they reach the engine. Everything
else is standard Vite + Tailwind scaffolding.

To drop it into an existing project or an online sandbox (StackBlitz,
CodeSandbox), copy the `src/` directory and install its four runtime dependencies:

```bash
npm install react react-dom lucide-react recharts
```

Tailwind CSS v4 supplies the utility classes; the range-input and scrollbar
styling lives in `src/index.css`.

---

## DGX Spark memory placement

Choose **NVIDIA DGX Spark** under Hardware, then choose a placement.

- **Single Spark** checks one full model and the selected batch against Node A.
- **One split model** assigns the first half of the layers to Node A, rounding up when the layer count is odd. Node B takes the remaining layers. Each node gets its share of weights, KV cache, and attention scratch plus a full fixed runtime baseline. Both nodes must fit. Each stream in the batch traverses both nodes.
- **Independent replicas** checks each node for a full copy of the model and its own cache and runtime costs. Batch is per replica. At batch three, two fitting replicas model six independent streams across the pair.

Each node starts at an illustrative **100 GiB** usable budget. Enter the memory available to the workload after host reservations. The published **128 GB unified memory** and **273 GB/s local memory bandwidth** are per node. If the published 128 GB is interpreted as decimal, it equals 119.21 GiB. The profiler flags higher budgets as hypothetical under that interpretation. Verify your measured usable budget. [NVIDIA DGX Spark specifications](https://www.nvidia.com/en-us/products/workstations/dgx-spark/)

The balanced split approximates uniform dense layers. Embeddings, output heads,
and uneven layers can change the actual placement. For a custom model, choose
its architecture when evaluating a split. The unknown option assumes a dense
model with estimated geometry. The Spark view reports offline memory estimates.
Backend support depends on the model, quantization, and placement. The paired
views omit throughput estimates. Hardware validation is pending. [NVIDIA vLLM cluster guide](https://build.nvidia.com/spark/vllm-cluster/overview)

---

## 🧮 How the numbers are derived

| Quantity | Formula |
|---|---|
| **Model weights** | `params × (bits_per_weight ÷ 8) × 1.2` — the 1.2 factor covers allocator padding and fragmentation on load |
| **KV cache** | `2 × layers × kv_heads × head_dim × context × batch × bytes_per_element` — grouped-query attention is assumed (8 KV heads) |
| **Runtime overhead** | Sum of the safety-margin buckets — a `1.5 GB` unallocated CUDA/runtime baseline, with operating system, driver, framework buffers, and temporary peaks at `0 GB` (not modeled yet) — plus 25% of the cache as attention scratch when Flash Attention is disabled |
| **Total required** | `weights + KV cache + runtime overhead` |
| **Bandwidth-model decode estimate** | `(decimal_bandwidth_GB/s × 10⁹ ÷ 2³⁰) ÷ weight_footprint_GiB` — manufacturer bandwidth is converted from decimal GB/s to GiB/s before division |
| **Offload penalty** | When the backend allows offload and it is viable, weights that spill out of VRAM are read at the selected system-memory bandwidth (Generic DDR at 60 GB/s by default, or a custom GB/s value), blended with device bandwidth as a weighted harmonic mean and then converted to GiB/s |

The decode estimate assumes the padded weight footprint is read once per step.
Compute, KV traffic, backend scheduling and interconnect limits can change actual
throughput. Batch throughput uses an assumed exponent of 0.85. A memory match
also depends on the runtime, device placement and actual allocatable memory.

For a discrete device, the spill estimate assumes sufficient host RAM and a
compatible format and backend. It requires room for KV cache and runtime memory
on the device. Unified-memory presets and EXL2 withhold the spill estimate.

Changing the system-memory profile only moves the spill estimate: a model that
fits entirely on the device keeps the same total and the same device-bandwidth
estimate. For example, a 70B Q4_K_M model at 16k context on an RTX 4090 needs
54.3 GB either way, with an estimate of about 1.8 tok/s at 60 GB/s and 5.0 tok/s
at 180 GB/s. DDR5 desktop and DDR5 server are reserved profile names with no
bandwidth and are not selectable until a sourced figure is added.

### Backend profiles

| Backend | Quantization formats | CPU-offload estimate |
|---|---|---|
| **Generic** | All catalog formats | Shown when the KV cache plus runtime memory fit |
| **llama.cpp** | GGUF formats in the catalog | Shown when the KV cache plus runtime memory fit |
| **Ollama** | GGUF formats in the catalog | Shown when the KV cache plus runtime memory fit |
| **MLX** | None tagged yet (the estimate keeps generic formulas) | Shown when the KV cache plus runtime memory fit |
| **ExLlamaV2** | EXL2 only | Withheld |
| **vLLM** | GGUF formats in the catalog (vLLM GGUF loading is experimental; EXL2 is not offered) | Withheld — CPU weight offload is not modeled |

No backend adds overhead or scales device bandwidth, and MLX adds no separate
Apple bandwidth figure.

Calculated memory footprints use GiB (2³⁰ bytes), while hardware preset
capacity values are compared as listed. The conventional view uses the familiar `GB`
label for both. DGX Spark workload budgets and results are labeled in GiB.
Apple Silicon unified-memory presets list the practically allocatable share,
not total system memory. The Acer Veriton GN100
/ NVIDIA GB10 preset models 128 GB of published physical LPDDR5X unified
memory, not a verified LLM-allocatable amount; OS, display, driver, and
runtime share that pool. Apple Silicon and GB10 share memory between CPU and GPU. Their results omit a separate host-memory spill estimate. Every assumption is restated in the app's
own **Model assumptions** panel and in the GB10 preset note.
