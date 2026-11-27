# OceanEmbed — CBAM U-Net Model

**Satellite Embedding-Based Deep Learning Framework for Reconstruction of Subsurface Ocean Temperature from Surface Ocean Observations**  
**Project:** Smart India Hackathon 2026 (SIH26066)

> **Implementation scope:** This repository currently contains the CBAM U-Net model architecture and software-level validation. It does not yet include training on real ocean data, dataset loading, a complete training pipeline, or scientific evaluation metrics. All test inputs are randomly generated tensors (`torch.randn`) used to verify tensor shapes, gradient flow, and numerical stability. **Passing these tests is software validation, not scientific validation.**

---

## Table of Contents

- [1. Overview](#1-overview)
- [2. Model Architecture](#2-model-architecture)
  - [Architecture Diagram](#architecture-diagram)
  - [Architecture Components](#architecture-components)
  - [CBAM Attention](#cbam-attention)
  - [Skip-Connection Alignment](#skip-connection-alignment)
  - [Spatial Embedding](#spatial-embedding)
- [3. Input and Output Format](#3-input-and-output-format)
- [4. Configuration](#4-configuration)
  - [Configuration Validation](#configuration-validation)
  - [Normalization Options](#normalization-options)
- [5. Target-Depth Mapping](#5-target-depth-mapping)
- [6. Repository Structure](#6-repository-structure)
- [7. Running the Tests](#7-running-the-tests)
- [8. Test Results](#8-test-results)
- [9. Implementation Review](#9-implementation-review)
- [10. Remaining Work and Integration Requirements](#10-remaining-work-and-integration-requirements)

---

## 1. Overview

OceanEmbed uses a convolutional encoder-decoder architecture based on U-Net, with **Convolutional Block Attention Module (CBAM)** attention integrated into its encoder, bottleneck, and decoder stages.

The model is designed to map surface-ocean observations to a multi-channel subsurface temperature prediction:

- **Input:** surface variables represented as a tensor with `C` channels.
- **Output:** predicted temperature values represented as a tensor with `D` depth channels.
- **Spatial dimensions:** the input height and width are preserved in the output.

The architecture is configurable: input channels, output depths, number of stages, channel widths, normalization, downsampling, and upsampling can be changed through `ModelConfig`.

### Current implementation status

| Component | Status |
|---|---|
| CBAM attention modules | Implemented |
| U-Net encoder-decoder | Implemented |
| Configurable model parameters | Implemented |
| BatchNorm, GroupNorm, and no-normalization options | Implemented |
| Odd and non-square input-size alignment | Implemented |
| Bottleneck embedding extraction | Implemented |
| Forward-pass validation | Tested |
| Backward-pass and optimizer-step validation | Tested |
| Real-data training | Not implemented |
| Dataset loading and preprocessing integration | Not implemented in this repository |
| Scientific evaluation metrics | Not implemented |

The model architecture in this repository was retained while configuration, validation, normalization options, and test coverage were extended.

---

## 2. Model Architecture

The network follows a U-Net-style encoder-decoder design. CBAM is integrated into every encoder block, the bottleneck, and every decoder block.

### Architecture Diagram

```mermaid
flowchart TB
    A(["Input Tensor<br/>[B, C, H, W]"])

    subgraph Encoder["ENCODER — Feature Extraction"]
        direction TB
        B["Input Conv Block<br/>C → base_channels"]
        E0["Encoder Block 0<br/>Double Conv + CBAM"]
        D0["Downsample ×2"]
        E1["Encoder Block 1<br/>Double Conv + CBAM"]
        D1["Downsample ×2"]
        E2["Encoder Block 2<br/>Double Conv + CBAM"]
        D2["Downsample ×2"]

        B --> E0 --> D0 --> E1 --> D1 --> E2 --> D2
    end

    BN["BOTTLENECK<br/>Convolution + CBAM<br/>Compact Spatial Embedding"]

    subgraph Decoder["DECODER — Feature Reconstruction"]
        direction TB
        U0["Decoder Block 0<br/>Upsample + Concatenate Skip 2<br/>Convolution + CBAM"]
        U1["Decoder Block 1<br/>Upsample + Concatenate Skip 1<br/>Convolution + CBAM"]
        U2["Decoder Block 2<br/>Upsample + Concatenate Skip 0<br/>Convolution + CBAM"]

        U0 --> U1 --> U2
    end

    O["1 × 1 Convolution Output Head<br/>D Channels · No Final Activation"]
    Y(["Output Tensor<br/>[B, D, H, W]"])

    A --> B
    D2 --> BN --> U0
    U2 --> O --> Y

    E2 -. "Skip 2" .-> U0
    E1 -. "Skip 1" .-> U1
    E0 -. "Skip 0" .-> U2

    classDef input fill:#dbeafe,stroke:#2563eb,color:#1e3a8a,stroke-width:2px
    classDef encoder fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef decoder fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef bottleneck fill:#f3e8ff,stroke:#9333ea,color:#581c87,stroke-width:2px
    classDef output fill:#dbeafe,stroke:#2563eb,color:#1e3a8a,stroke-width:2px

    class A input
    class B,E0,D0,E1,D1,E2,D2 encoder
    class U0,U1,U2 decoder
    class BN bottleneck
    class O,Y output

    style Encoder fill:#f0fdf4,stroke:#16a34a,stroke-width:2px
    style Decoder fill:#fffbeb,stroke:#d97706,stroke-width:2px
```

### Architecture Components

1. **Input convolution block**
   - Maps the `C` input surface-variable channels to `base_channels`.

2. **Encoder blocks**
   - Each encoder block uses two convolution operations, with normalization and activation (`Conv → Norm → Activation`, repeated twice).
   - CBAM attention is applied within the block.
   - A separate downsampling operation follows each encoder stage.
   - Downsampling halves the spatial dimensions.
   - The channel count grows according to `channel_multiplier`, subject to `max_channels`.

3. **Bottleneck**
   - Processes the deepest, lowest-resolution feature map.
   - Applies convolution and CBAM attention.
   - Its output is the compact spatial embedding exposed by the model.

4. **Decoder blocks**
   - Upsample the incoming feature map.
   - Concatenate the corresponding encoder skip connection along the channel dimension.
   - Align spatial dimensions when necessary.
   - Apply convolution and CBAM to fuse the combined features.

5. **Output head**
   - Uses a `1 × 1` convolution to produce `D` output channels.
   - There is **no final sigmoid, softmax, or clamping operation**.
   - This is a continuous regression output, not a classification output.

### CBAM Attention

CBAM is implemented in `models/cbam.py` and contains two sequential attention mechanisms.

**1. Channel attention**

- Applies global average pooling and global max pooling across the spatial dimensions.
- Passes the pooled representations through a shared two-layer MLP, implemented using `1 × 1` convolutions.
- Adds the results and applies a sigmoid function to obtain channel-wise attention weights.

**2. Spatial attention**

- Computes average and max projections across the channel dimension.
- Concatenates the two projections into a two-channel feature map.
- Applies a convolution followed by sigmoid to obtain spatial attention weights.

The spatial-attention kernel size must be odd and at least `3`. Invalid values raise an explicit `ValueError`.

The operations are applied sequentially:

```text
Input Feature Map
       |
       v
Channel Attention
       |
       v
Spatial Attention
       |
       v
Refined Feature Map
```

This follows the sequential channel-then-spatial attention arrangement described in the original CBAM paper (Woo et al., 2018).

### Skip-Connection Alignment

Input dimensions are not necessarily divisible by `2^num_stages`. For example, the project brief includes a non-power-of-two spatial size such as `301 × 481`.

The decoder therefore does not assume that an upsampled feature map will automatically match the corresponding encoder feature map.

The implementation in `models/blocks.py::_align_and_concat`:

1. Upsamples toward the spatial size of the corresponding skip feature.
2. Center-pads or center-crops the upsampled tensor when required.
3. Concatenates the aligned tensors along the channel dimension.

This behavior was tested with both `301 × 481` and an additional odd, asymmetric input size of `67 × 53` using four stages.

### Spatial Embedding

The model provides:

```python
prediction, embedding = model.forward_with_embedding(x)
```

The embedding is the bottleneck output after CBAM attention, when CBAM is enabled.

Its shape is:

```text
[B, C_bottleneck, H_bottleneck, W_bottleneck]
```

The embedding is a **spatial feature map**, not a single flattened vector. Its spatial structure is preserved.

Important implementation details:

- `forward()` calls `forward_with_embedding()` internally and returns only the prediction.
- The embedding remains connected to the autograd graph; it is not automatically detached.
- Gradients can therefore flow through the embedding during training.
- For detached analysis, callers can explicitly use `embedding.detach()`.

---

## 3. Input and Output Format

The model uses PyTorch's channels-first tensor format.

| Tensor | Shape | Description |
|---|---|---|
| Input | `[B, C, H, W]` | Surface-ocean input variables |
| Output | `[B, D, H, W]` | Subsurface temperature prediction |

Where:

- `B` = batch size
- `C` = number of input surface-variable channels
- `D` = number of output depth channels
- `H` = input height
- `W` = input width

`C` and `D` are configured through `ModelConfig`. `H` and `W` are inferred from the input tensor at runtime and preserved in the output.

### Intended Surface Input Variables

The currently intended input-variable set includes:

| Variable | Description |
|---|---|
| SST | Sea Surface Temperature |
| SSS | Sea Surface Salinity |
| SSH/SLA | Sea Surface Height or Sea Level Anomaly |
| Current-U | Eastward current component |
| Current-V | Northward current component |
| Wind-U | Eastward wind component |
| Wind-V | Northward wind component |
| Land-sea mask | Land/ocean mask |

This list suggests eight channels if all variables are included. However, the final channel count and ordering must be determined by the preprocessing pipeline.

**Important:** SSH and SLA are not treated as interchangeable by the model. The preprocessing pipeline must document which variable is supplied and maintain a consistent channel ordering.

The model does not impose physical meaning on individual channel indices; it only expects the configured number of channels.

The current `ModelConfig` defaults (`in_channels=5`, `out_depths=13`) are retained from an earlier working test specification. They are configurable placeholders, not a statement that the final dataset must use those values.

---

## 4. Configuration

Model parameters are defined in `configs/model_config.py` using the `ModelConfig` dataclass.

| Parameter | Description |
|---|---|
| `in_channels` | Number of input surface-variable channels (`C`) |
| `out_depths` | Number of output depth channels (`D`) |
| `target_depths` | Optional physical-depth metadata for output channels |
| `base_channels` | Channel count after the input convolution |
| `num_stages` | Number of encoder downsampling stages |
| `channel_multiplier` | Channel growth factor at each encoder stage |
| `max_channels` | Maximum permitted channel count |
| `use_cbam` | Enables or disables CBAM attention |
| `cbam_reduction_ratio` | Channel-attention MLP reduction ratio |
| `cbam_spatial_kernel_size` | Spatial-attention convolution kernel size |
| `conv_kernel_size` | Convolution kernel size used in convolution blocks |
| `norm` | Normalization mode: `batch`, `group`, or `none` |
| `group_norm_groups` | Requested GroupNorm group count |
| `activation` | Activation function: `relu` or `leaky_relu` |
| `dropout` | Dropout probability |
| `downsample_mode` | Downsampling method: `maxpool` or `stride` |
| `upsample_mode` | Upsampling method: `bilinear`, `nearest`, or `transpose` |

### Configuration Validation

`ModelConfig.__post_init__` performs explicit validation and raises descriptive `ValueError` exceptions for invalid configurations.

The checks include:

- `in_channels`, `out_depths`, and `base_channels` must be at least `1`.
- `num_stages` and `channel_multiplier` must be at least `1`.
- `max_channels` must be greater than or equal to `base_channels`.
- `cbam_reduction_ratio` must be at least `1`.
- `cbam_spatial_kernel_size` must be odd and at least `3`.
- `conv_kernel_size` must be odd.
- `dropout` must be within `[0, 1]`.
- `norm`, `downsample_mode`, and `upsample_mode` must use supported values.
- `group_norm_groups` must be at least `1` when `norm="group"`.
- If `target_depths` is supplied, its length must equal `out_depths`.

### Normalization Options

`ConvBlock` in `models/blocks.py` supports three normalization modes.

| Mode | Implementation | Description |
|---|---|---|
| `batch` | `nn.BatchNorm2d` | Normalizes using batch statistics; may be less reliable with very small batches |
| `group` | `nn.GroupNorm` | Normalizes within each sample and is independent of batch size |
| `none` | No normalization layer | Disables normalization |

**GroupNorm compatibility handling**

GroupNorm requires the number of groups to divide the channel count evenly. Since the model's channel count can change between stages, the configured group count may not divide every layer's channel count.

To handle this, the implementation resolves a safe group count independently for each layer:

- Uses `ModelConfig.safe_group_count(num_channels)` or the internal `_safe_group_count` helper.
- Selects the largest divisor of the layer's channel count that is less than or equal to `group_norm_groups`.
- Avoids requiring users to manually configure a different group count for every stage.

GroupNorm is provided as an option to evaluate, not as a claim that it is always better than BatchNorm. The appropriate choice depends on the eventual dataset and training batch size.

---

## 5. Target-Depth Mapping

`out_depths` (`D`) defines only the number of output channels. The model itself does not assign a physical depth in metres to each output channel.

The mapping between output-channel index and physical depth must be maintained by the training and evaluation pipeline.

The target-depth list documented in the current model specification is:

```text
10, 20, 50, 75, 100, 125, 150, 200, 300, 500, 700, 800, 1000 metres
```

This list is not assumed to be finalized. It depends on the preprocessing configuration.

If useful, `ModelConfig.target_depths` can store the physical-depth list as optional metadata. When provided, its length must match `out_depths`. The model does not use this metadata in its forward pass or architecture logic.

---

## 6. Repository Structure

```text
oceanembed/
│
├── models/
│   ├── __init__.py
│   ├── cbam.py              # ChannelAttention, SpatialAttention, CBAM
│   ├── blocks.py            # ConvBlock, Downsample, Upsample,
│   │                        # EncoderBlock, DecoderBlock
│   └── cbam_unet.py         # CBAMUNet model
│
├── configs/
│   └── model_config.py      # ModelConfig dataclass and validation
│
├── scripts/
│   └── test_model.py        # Model validation and test suite
│
└── README.md
```

---

## 7. Running the Tests

From the repository root, run:

```bash
python scripts/test_model.py
```

The test script performs the following checks.

### 1. Forward-pass shape and sanity tests

Seven cases check output dimensions and numerical finiteness. They cover:

- Different input-channel counts (`C = 5, 8, 9`).
- Different output-depth counts (`D = 13, 20`).
- Non-square input dimensions (`80 × 120`).
- Odd, non-power-of-two-divisible dimensions (`301 × 481`).
- A four-stage stride/transpose configuration.
- CBAM enabled and disabled.
- GroupNorm with batch size `1`.

Each case checks that the output shape is `[B, D, H, W]` and that all output values are finite.

### 2. Backward-pass and optimizer-step tests

Three cases run:

1. Forward pass.
2. MSE loss calculation using random data.
3. `loss.backward()`.
4. Finite-gradient checks for trainable parameters.
5. One `torch.optim.Adam` optimizer step.

The cases cover the primary configuration, a configuration derived from the `301 × 481` stress test, and a GroupNorm configuration.

### 3. Embedding-extraction tests

Two cases call `forward_with_embedding()` and report input, embedding, and output shapes:

- The primary test configuration.
- An input with odd spatial dimensions.

### 4. Architecture summary

The script also prints a model summary, including parameter counts per module, for the primary configuration.

---

## 8. Test Results

**Validation type:** software-level testing only. These results do not demonstrate scientific accuracy or performance on real ocean observations.

**Recorded test environment:**

- Python `3.12.3`
- PyTorch `2.14.0+cu130`
- CPU execution

**Command:**

```bash
python scripts/test_model.py
```

### Forward-Pass Tests — 7 Passed

All seven cases passed the output-shape and finite-value checks.

| Case | Input shape | Output shape | Parameters |
|---|---:|---:|---:|
| Current test spec (`C=5`, `D=13`) | `[2, 5, 64, 64]` | `[2, 13, 64, 64]` | 3,454,927 |
| Alternate config (`C=9`, `D=20`) | `[1, 9, 96, 96]` | `[1, 20, 96, 96]` | 1,946,089 |
| Non-square input | `[2, 5, 80, 120]` | `[2, 13, 80, 120]` | 3,454,927 |
| Odd-size stress test | `[1, 5, 301, 481]` | `[1, 13, 301, 481]` | 866,053 |
| Stride/transpose, 4 stages | `[2, 5, 67, 53]` | `[2, 13, 67, 53]` | 4,519,145 |
| CBAM disabled | `[2, 5, 64, 64]` | `[2, 13, 64, 64]` | 3,409,933 |
| GroupNorm (`B=1`, `C=8`) | `[1, 8, 64, 64]` | `[1, 13, 64, 64]` | 1,945,698 |

### Backward-Pass and Optimizer-Step Tests — 3 Passed

| Case | MSE loss on random data | Gradient check | Adam step |
|---|---:|---|---|
| Current spec, `[2, 5, 64, 64]` | 1.009605 | PASS (91/91 parameters) | PASS |
| `301 × 481`-derived config, `[1, 5, 61, 97]` | 1.045344 | PASS (91/91 parameters) | PASS |
| GroupNorm, `[1, 8, 64, 64]` | 1.031174 | PASS (91/91 parameters) | PASS |

All trainable parameters received finite gradients in every case: zero missing gradients and zero NaN/Inf gradients.

These checks confirm that the computation graph is connected and that an optimizer step can execute. They do **not** establish that the model will learn useful relationships from real oceanographic data.

### Embedding-Extraction Tests — 2 Passed

| Case | Input shape | Embedding shape | Output shape |
|---|---|---|---|
| Current spec | `(2, 5, 64, 64)` | `(2, 256, 8, 8)` | `(2, 13, 64, 64)` |
| Odd spatial dimensions | `(1, 5, 301, 481)` | `(1, 128, 37, 60)` | `(1, 13, 301, 481)` |

Both tests confirm that the embedding remains a spatial feature map rather than being flattened into a vector.

### Primary Configuration Parameter Count

For the primary test configuration (`C=5`, `D=13`, `num_stages=3`, `base_channels=32`), the model contains:

**3,454,927 parameters**

The recorded revision did not add parameters to this default configuration. GroupNorm and the optional target-depth metadata are opt-in.

---

## 9. Implementation Review

The model implementation was reviewed for hidden assumptions and common architectural issues.

| Review item | Result |
|---|---|
| Hardcoded input-channel count | None found |
| Hardcoded output-depth count | None found |
| Hardcoded spatial dimensions | None found |
| Non-divisible spatial dimensions | Handled through decoder alignment |
| Encoder/decoder channel compatibility | Reviewed and consistent |
| Skip-connection channel compatibility | Reviewed |
| Final output activation | No sigmoid, softmax, or clamp |
| In-place activation/autograd hazards | Reviewed; no issue identified |
| Unnecessary embedding detachment | None; embedding remains connected to autograd |
| Spatial-attention kernel validation | Replaced bare `assert` with explicit `ValueError` |
| Model configuration validation | Extended to cover the documented configuration fields |

The review found no need to change the core architecture in the recorded revision. The changes focused on configuration validation, normalization options, and test coverage.

---

## 10. Remaining Work and Integration Requirements

The following tasks remain before the model can be integrated into a complete training and evaluation workflow.

- [ ] **Finalize input-channel count:** confirm `C` after the preprocessing pipeline finalizes the surface-variable set.
- [ ] **Finalize input-channel ordering:** document a fixed mapping between channel indices and variables such as SST, SSS, SSH/SLA, currents, and winds.
- [ ] **Finalize output-depth count:** confirm `D` and the physical depth associated with each output channel.
- [ ] **Update depth metadata:** populate `ModelConfig.target_depths` with the finalized physical depths, if required.
- [ ] **Define land and missing-data handling:** choose a masking strategy. NaNs over land must be handled upstream; this model does not currently implement NaN handling.
- [ ] **Select normalization:** evaluate `norm="batch"` versus `norm="group"` once the real training batch size and dataset characteristics are known.
- [ ] **Implement the dataset loader:** connect preprocessed oceanographic data to the model.
- [ ] **Implement the training pipeline:** add the training loop, a task-appropriate loss function, and a learning-rate schedule.
- [ ] **Implement evaluation:** define and calculate suitable evaluation metrics using real data.

The current MSE calculation is used only for software sanity testing. The final training loss and evaluation metrics have not yet been selected or implemented.

---

## Acknowledgement of Validation Scope

The tests in this repository establish that the implemented model can execute forward and backward passes across the documented configurations, preserve spatial output dimensions, extract its bottleneck embedding, and complete optimizer steps with finite gradients.

They do not establish predictive accuracy, oceanographic validity, or generalization to unseen observations. Those require training and evaluation using the project's real, appropriately preprocessed oceanographic datasets.
