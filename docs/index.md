---
title: Deformable sampling operators for PyTorch
description: Multi-scale deformable attention, deformable sampling and deformable convolution for PyTorch, with Triton and CUDA kernels tuned for encoder-scale training.
hero:
  variant: minimal
  lead: Multi-scale deformable attention, deformable sampling and deformable convolution for PyTorch, with Triton and CUDA kernels tuned for the encoder-scale workload of Mask2Former-style training.
  links:
    - label: Get started
      to: /get-started/installation
      trailingIcon: i-lucide-arrow-right
    - label: Docs
      to: /api/deformops
      color: neutral
      variant: outline
    - label: GitHub
      to: https://github.com/tue-p8n/deformops
      target: _blank
      icon: i-simple-icons-github
      color: neutral
      variant: ghost
---

```bash
pip install deformops
```

DeformOps provides three deformable sampling operators as `torch.nn` layers and as functions.
Each layer runs on CPU through plain PyTorch and on CUDA through Triton or CUDA kernels,
and the library picks the kernel by device, GPU architecture and training precision.
The kernels are described in
[Efficient Multi-Scale Deformable Attention on GPUs](https://openreview.net/forum?id=Q4jZ7zKNKx)
(TMLR 2026).

## Operators

| Operator | Layer | Used by |
| :-- | :-- | :-- |
| [Multi-scale deformable attention](/guides/operators/multi-scale-attention) | `MultiScaleDeformAttn2d` | Deformable DETR, Mask2Former |
| [Deformable sampling](/guides/operators/sampling) | `DeformAttn2d`, `DeformSample2d` | InternImage |
| [Deformable convolution](/guides/operators/convolution) | `DeformConv2d` | Deformable ConvNets v1 and v2 |

## What it gives you

- **Zero-buffer kernels.**
  The backward of multi-scale attention writes into the value gradient without an intermediate sampling buffer.
  At encoder scale, the paper measures forward and backward peak memory 71% below the reference for the CUDA kernel
  and 88% below for the native-bfloat16 Triton kernel.
- **Triton kernels for every operator.**
  They compile at runtime, so a GPU install needs no CUDA toolkit.
- **Automatic backend selection** by device, GPU architecture and training precision.
  See [Backend selection](/guides/backends/selection).
- **Half precision throughout.**
  Training in bfloat16 is the recommended setting.
  See [Numerical precision](/guides/backends/precision).
- **Compile and export.**
  Every operator is a registered `torch.library` operator with autograd,
  so models run under `torch.compile`, `torch.export` and AOTInductor.
  See [Compile and export](/guides/backends/compile-and-export).
- **Ready-made models.**
  Mask2Former and Deformable DETR load from Hugging Face checkpoints with their deformable attention replaced.
  See [Models and integrations](/guides/models).
- **Parallel-safe kernel builds.**
  When several processes compile the same CUDA kernel, such as the ranks of a multi-GPU job,
  a file lock runs one build at a time,
  and a build killed mid-compile leaves no stale lock behind.
