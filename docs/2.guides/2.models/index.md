---
title: Models and integrations
description: Mask2Former and Deformable DETR with deformable attention replaced by DeformOps, and the patch helpers for other models.
navigation:
  title: Models and integrations
  icon: i-lucide-boxes
---

DeformOps ships two complete model graphs and the helpers that build them.
Each model package loads the upstream graph and replaces only its deformable attention.
Mask2Former also replaces the `einsum` mask predictor, which obstructs export,
and the scipy-backed Hungarian matcher.
Architecture, weights and post-processing stay upstream.

| Model | Class | What DeformOps replaces | Extra |
| :-- | :-- | :-- | :-- |
| [Mask2Former](/guides/models/mask2former) | `deformops.models.Mask2Former` | Multi-scale attention, the mask predictor and the matcher | `deformops[mask2former]` |
| [Deformable DETR](/guides/models/deformable-detr) | `deformops.models.DeformableDETR` | The Hugging Face multi-scale attention core | `deformops[deformable-detr]` |

```bash
pip install "deformops[mask2former]"      # transformers + torchmatch
pip install "deformops[deformable-detr]"  # transformers + timm
```

The base install has neither `transformers` nor `torchmatch`.
Importing a model class without its extra raises an error that names the extra to install.

The patched graphs compile and export on every backend.
The tests run each recipe on both models, on every backend and with `backend=None`.
See [Compile and export](/guides/backends/compile-and-export).

[Patching other models](/guides/models/patching) covers the lower-level helpers:
the overrides are importable without the full graph,
and models built on mmcv, such as the mmdet 3.x Deformable DETR and DINO, run on DeformOps through `patch(model)`.
