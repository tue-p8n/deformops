# DeformOps

`deformops` is a PyTorch library of three deformable sampling operators:
single-scale deformable sampling,
classic deformable convolution,
and multi-scale deformable attention (MSDA).
Its CUDA and Triton kernels are tuned for the encoder-scale workload
that dominates Mask2Former-style training:
5k to 22k queries per call in the pixel decoder.
[Efficient Multi-Scale Deformable Attention on GPUs](https://openreview.net/forum?id=Q4jZ7zKNKx)
(TMLR 2026)
describes the kernel design and its measurements.

- **Zero-buffer kernels.**
  The multi-scale attention backward writes into the value gradient
  with no intermediate sampling buffer.
  At encoder scale, the paper measures forward and backward peak memory
  71% below the reference for the CUDA kernel
  and 88% below for the native-bfloat16 Triton kernel.
- **Triton kernels** for all three operators,
  with multi-scale attention measured in the paper on Ampere and Hopper GPUs.
- **Automatic backend selection** by device, GPU architecture and training precision.
- **Half precision** (bfloat16 and float16) throughout;
  bfloat16 is the recommended training dtype.
- **Parallel-safe kernel builds.**
  When several processes compile the same CUDA kernel at once,
  such as the ranks of a multi-GPU job,
  a file lock runs one build at a time,
  and a build killed mid-compile leaves no stale lock behind.

## Documentation

The documentation is at <https://tue-p8n.github.io/deformops>:
[installation](https://tue-p8n.github.io/deformops/get-started/installation),
[guides](https://tue-p8n.github.io/deformops/guides),
[reference](https://tue-p8n.github.io/deformops/reference),
and the generated [docs](https://tue-p8n.github.io/deformops/api).

## Installation

```bash
pip install deformops
```

`deformops` supports Python 3.12 and 3.13
and needs PyTorch 2.11 through 2.15.
A bare install needs only `torch`
and gives the eager backends on any platform.
The GPU kernels need Linux x86-64 and a CUDA-capable GPU.
[Installation](https://tue-p8n.github.io/deformops/get-started/installation)
covers extras, the prebuilt CUDA wheels and builds from source.

## Quickstart

Multi-scale deformable attention takes a query, reference points,
the flattened feature pyramid, and the shape and start offset of each level.

```python
import torch
from deformops.nn import MultiScaleDeformAttn2d

layer = MultiScaleDeformAttn2d(dim=256, num_heads=8, num_levels=4, num_points=4)

query = torch.randn(1, 300, 256)
reference = torch.rand(1, 300, 4, 2)  # normalized to [0, 1]
value = torch.randn(1, 5440, 256)  # the four feature maps, flattened
shapes = torch.tensor([[64, 64], [32, 32], [16, 16], [8, 8]])
starts = torch.tensor([0, 4096, 5120, 5376])  # prefix sum of H * W

out = layer(query, reference, value, shapes, starts)  # (1, 300, 256)
```

Single-scale deformable sampling and deformable convolution take NCHW tensors.

```python
from deformops.nn import DeformConv2d, DeformSample2d

x = torch.randn(1, 64, 32, 32)

sample = DeformSample2d(dim=64, kernel_size=3, groups=4)
y = sample(x)  # (1, 64, 32, 32)

conv = DeformConv2d(64, 64, kernel_size=3, padding=1)
offset = torch.randn(1, 2 * 9, 32, 32)  # (dy, dx) per kernel point
mask = torch.rand(1, 9, 32, 32)  # omit for v1
z = conv(x, offset, mask)  # (1, 64, 32, 32)
```

On a CUDA device, the default `backend=None` selects a kernel by device,
GPU architecture and training precision.
Pass a `Backend` to pick one.

```python
from deformops.registry import Backend

layer = MultiScaleDeformAttn2d(dim=256, num_heads=8, num_levels=4, backend=Backend.EAGER)
```

## Support

Report bugs and propose changes through GitHub issues and pull requests;
for questions about the method, see the [paper](https://openreview.net/forum?id=Q4jZ7zKNKx).

## Contributing

[CONTRIBUTING.md](https://github.com/tue-p8n/deformops/blob/main/CONTRIBUTING.md)
describes the layout, conventions, commands and CI.
The design notes behind the kernels and the dispatch live in
[design](https://github.com/tue-p8n/deformops/tree/main/design).

## Citation

Cite the paper that introduced each operator you use.

### Multi-scale deformable attention

This covers `MultiScaleDeformAttn2d`, `registry.msda`,
and the Mask2Former, Deformable DETR and mmcv integrations.
Cite Deformable DETR for the operator and Efficient MSDA for the kernels.

```bibtex
@inproceedings{zhu2021deformable,
  title     = {Deformable {DETR}: Deformable Transformers for End-to-End Object Detection},
  author    = {Zhu, Xizhou and Su, Weijie and Lu, Lewei and Li, Bin and Wang, Xiaogang and Dai, Jifeng},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2021},
  url       = {https://openreview.net/forum?id=gZ9hCDWe6ke}
}

@article{stolle2026efficient,
  title   = {Efficient Multi-Scale Deformable Attention on GPUs},
  author  = {Stolle, Kurt H. W.},
  journal = {Transactions on Machine Learning Research},
  year    = {2026},
  url     = {https://openreview.net/forum?id=Q4jZ7zKNKx}
}
```

### Deformable convolution

This covers `DeformConv2d` and `integrations.torchvision.deform_conv2d`.
Cite v1, and v2 as well if you pass a modulation mask.

```bibtex
@inproceedings{dai2017deformable,
  title     = {Deformable Convolutional Networks},
  author    = {Dai, Jifeng and Qi, Haozhi and Xiong, Yuwen and Li, Yi and Zhang, Guodong and Hu, Han and Wei, Yichen},
  booktitle = {Proceedings of the IEEE International Conference on Computer Vision (ICCV)},
  year      = {2017},
  pages     = {764--773},
  doi       = {10.1109/ICCV.2017.89}
}

@inproceedings{zhu2019deformable,
  title     = {Deformable {ConvNets} v2: More Deformable, Better Results},
  author    = {Zhu, Xizhou and Hu, Han and Lin, Stephen and Dai, Jifeng},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2019},
  pages     = {9300--9308},
  doi       = {10.1109/CVPR.2019.00953}
}
```

### Single-scale deformable sampling

This covers `DeformAttn2d` and `DeformSample2d`,
which implement the deformable convolution v3 (DCNv3) operator introduced in InternImage.

```bibtex
@inproceedings{wang2023internimage,
  title     = {{InternImage}: Exploring Large-Scale Vision Foundation Models with Deformable Convolutions},
  author    = {Wang, Wenhai and Dai, Jifeng and Chen, Zhe and Huang, Zhenhang and Li, Zhiqi and Zhu, Xizhou and Hu, Xiaowei and Lu, Tong and Lu, Lewei and Li, Hongsheng and Wang, Xiaogang and Qiao, Yu},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2023},
  pages     = {14408--14419},
  doi       = {10.1109/CVPR52729.2023.01385}
}
```

## Resources

- [PyTorch Blog on Triton kernel optimization](https://pytorch.org/blog/accelerating-triton/)

## License

MIT. See [LICENSE](https://github.com/tue-p8n/deformops/blob/main/LICENSE).
