---
title: Get started
description: Install DeformOps and run the three deformable operators.
navigation:
  title: Get started
  icon: i-lucide-rocket
---

DeformOps is a PyTorch library of three deformable sampling operators.
Each samples an input at positions displaced by learned offsets, with bilinear interpolation,
so a layer can look where the content is rather than on a fixed grid.

| Operator | Layer | Functional form |
| :-- | :-- | :-- |
| Multi-scale deformable attention | `deformops.nn.MultiScaleDeformAttn2d` | `deformops.registry.msda` |
| Deformable sampling | `deformops.nn.DeformAttn2d`, `deformops.nn.DeformSample2d` | `deformops.registry.attn` |
| Deformable convolution | `deformops.nn.DeformConv2d` | `deformops.registry.conv` |

The pages in this section take a new reader from an install to a first call.

1. [Installation](/get-started/installation) covers the package, its extras, the prebuilt CUDA wheels and the build from source.
2. [Quickstart](/get-started/quickstart) runs each operator once on a small input.

The [guides](/guides) explain each operator, the ready-made models, and how kernels are chosen, loaded and exported.
The [reference](/reference) lists environment variables, shape conventions and errors,
and the [Docs](/api) section is generated from the source.
