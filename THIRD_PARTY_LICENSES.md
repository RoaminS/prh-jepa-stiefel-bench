# Third-Party Licenses & Attribution

This repository (`RoaminS/prh-jepa-stiefel-bench`) is licensed under the **Apache License 2.0** (`LICENSE`).

## 1. Upstream CSV Data from `galilai-group/prh-proof` (MIT License)

The two compact CSV benchmark tables under `results/upstream_prh_proof_data/` (`phase_grid.csv`, 145 published GPU runs; `text_sources.csv`, text-source ablation) originate verbatim from [`galilai-group/prh-proof`](https://github.com/galilai-group/prh-proof) (Balestriero & LeCun, *A Proof of the Platonic Representation Hypothesis for Joint-Embedding Predictive Architectures*, `arXiv:2610.39302`, 2026) and remain under their original MIT License:

```text
MIT License

Copyright (c) 2026 Randall Balestriero and Yann LeCun

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 2. External Datasets & Pretrained Checkpoints (Not Redistributed)

No model weights (`.pt`, `.safetensors`) or Flickr30k images are redistributed in this repository. Evaluation scripts download public checkpoints/datasets directly at runtime subject to their respective upstream licenses:
- **Flickr30k** (Young et al., 2014) — research benchmark dataset.
- **DINOv2 / DINOv2-with-registers / DINOv3** (Meta AI, Oquab et al. 2023; Darcet et al. 2023; Siméoni et al. 2025).
- **IBM Granite Embedding (`granite-embedding-small-english-r2`)** (IBM, Apache-2.0).
- **Qwen3-Embedding (`0.6B`, `4B`)** (Qwen Team, Apache-2.0).
- **DistilGPT-2** (HuggingFace / OpenAI).
