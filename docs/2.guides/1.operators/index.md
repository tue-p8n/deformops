---
title: Operators
description: The three deformable sampling operators of DeformOps and how to choose between them.
navigation:
  title: Operators
  icon: i-lucide-grid-2x2
---

All three operators sample an input at positions displaced by offsets that a network predicts,
and combine the samples with bilinear interpolation.
They differ in what they combine the samples with.

| Operator | Samples | Combined with | Page |
| :-- | :-- | :-- | :-- |
| Multi-scale deformable attention | A pyramid of feature maps | Attention weights, jointly over levels and points | [Multi-scale deformable attention](/guides/operators/multi-scale-attention) |
| Deformable sampling | One feature map | Aggregation weights predicted per point | [Deformable sampling](/guides/operators/sampling) |
| Deformable convolution | One feature map | A convolution weight, and an optional mask | [Deformable convolution](/guides/operators/convolution) |

Each operator has a layer in `deformops.nn`
and a functional form in `deformops.registry`.
The layer owns the projections that predict offsets and weights.
The functional form takes the operands the layer would hand to the kernel.

A drop-in for `torchvision.ops.deform_conv2d` is on its own page,
[torchvision drop-in](/guides/operators/torchvision).
The [conventions reference](/reference/conventions) lists the layout rules each operator follows.
