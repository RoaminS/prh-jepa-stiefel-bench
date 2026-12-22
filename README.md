# PRH-JEPA-Stiefel-Bench — Theory-Derived PyTorch Toolkit & Reproducible Empirical Companion

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Preprint DOI](https://img.shields.io/badge/Preprint-10.5281%2Fzenodo.25486988-0072B2.svg)](https://doi.org/10.5281/zenodo.25486988)
[![Palomar Registry](https://img.shields.io/badge/Palomar-PALOMAR--2026--12--19--000238-009E73.svg)](https://palomar-registry.org/entry.html?id=PALOMAR-2026-12-19-000238&version=1)

Reproducible Python toolkit, benchmark scripts, verified raw JSON/CSV artifacts, and figure-generation pipeline accompanying:

> **Romain Kocupyr** (ORCID [`0009-0004-3798-8232`](https://orcid.org/0009-0004-3798-8232)),
> *Certified Extensions of the Good-View Platonic Representation Hypothesis: Unequal-Dimension Stiefel Alignment, Anisotropic Modal Noise, and Real-Time Frozen Foundation Model Stitching* (2026).
> - **Preprint (Zenodo, CC BY 4.0):** https://doi.org/10.5281/zenodo.25486988 (concept DOI `10.5281/zenodo.25486987`)
> - **HAL Preprint Mirror:** `hal-05918669v1` (`cs.LG` / `cs.CV`, submitted Dec 21, 2026)
> - **Lean 4.36.0 Formal Proofs (12/12 theorems + 22 `NonVacuity`):** [`RoaminS/prh-jepa-extended-lean4`](https://github.com/RoaminS/prh-jepa-extended-lean4) (`v1.0.0`, commit `10f25d6`, Zenodo [`10.5281/zenodo.25452949`](https://doi.org/10.5281/zenodo.25452949), Palomar [`PALOMAR-2026-12-19-000238` v1](https://palomar-registry.org/entry.html?id=PALOMAR-2026-12-19-000238&version=1))

---

## 30-Second Quickstart (CPU, Zero GPU Required)

```bash
pip install -e ".[figures]"

# 1. Run fast CPU unit tests for all 5 theory-derived building blocks (< 5 s)
PYTHONPATH=. python3 -m unittest discover -s tests -v

# 2. Live-verify all metrics + refit Theorem 12 scaling law on all 145 real GPU runs (< 3 s)
python3 -I -B scripts/verify_empirical_artifact.py

# 3. Regenerate all 4 publication vector PDF figures into figures/ (< 5 s)
python3 scripts/generate_figures.py
```

### Drop-in PyTorch API (`prh_jepa_stiefel`)

```python
import torch
from prh_jepa_stiefel import (
    BarCovLoss,
    AdaptiveRidgeStiefelAdapter,
    StiefelResidualAdapter,
    anisotropic_modal_noise_matrices,
    spectral_consensus_restarts,
    BoundedScalingLaw6P,
)

# 1. Batch-size-invariant anti-collapse regularizer (Theorem 11)
loss_fn = BarCovLoss(beta=0.5, eps=1e-4, center_weight=0.25)
reg_loss = loss_fn(torch.randn(256, 64))

# 2. Unequal-dimension Stiefel alignment keeping target FAISS indices strictly untouched (rho_b = 1.0)
adapter = AdaptiveRidgeStiefelAdapter.fit_adaptive(
    pairs_vision, pairs_text, preserve_target_index=True, seed=42
)
projected_native = adapter.map_native(query_vision)          # lives directly in text FAISS space!
S_shrink, S_noise = adapter.anisotropic_noise_matrices()     # Theorem 8(c) I - Sigma Sigma^T

# 3. Zero-initialized ResMLP anchored on the exact closed-form Stiefel map
resmlp = StiefelResidualAdapter(adapter, hidden_dim=1536, dropout=0.20)
```

---

## Traceability Map: Lean 4 Theorem → Algorithm → Verified Artifact

| Lean 4 Theorem (`PRHJEPA.*`) | Module (`prh_jepa_stiefel`) | Benchmark Script & Raw Artifact | Headline Verified Result |
|---|---|---|---|
| **T5** (`lossy_channel_platonic_bounds`) | Data-processing audit | `benchmarks/bench4_scaling_law_and_views.py` → `results/axe_b/results_bench4.json` | Paraphrase recovers only `8.9%` of WIT gap (`2.24M`) |
| **T7, T8(a–b)** (`stiefel_*`) | `OASStiefelAdapter`, `AdaptiveRidgeStiefelAdapter`, `StiefelResidualAdapter` | `benchmarks/kaggle_dinov3_convnext_to_qwen3_4b.py`, `benchmarks/kaggle_dinov3_academic_eval_1k5k.py` → `results/dinov3_qwen3_scaling/metrics_academic.json` | `DINOv3 → Qwen3-4B`: **61.2 % I→T R@1**, **50.7 % T→I R@1** (`+11.2 pts` over `prh whitened`, FAISS untouched); prevents `2.4×–3.3×` collapse at `N=100` |
| **T8(c–d)** (`I - ΣΣᵀ ⪰ 0`) | `anisotropic_modal_noise_matrices` | `benchmarks/kaggle_test3_captioning_thm8c.py` → `results/flickr30k_test3_captioning/test3_captioning_results.json` | `10.9×–67.7×` cross-modal anisotropy across 9 real models; **+6.8 pts** Granite cosine & **+4.3 pts** Unigram-F1 vs `iso_mean` (`+3.45` / `+3.31` vs `iso_rms`) |
| **T11** (`soft_anticollapse_phase_transition`) | `BarCovLoss` | `benchmarks/bench1cd_thm11_and_batch_drift.py`, `benchmarks/kaggle_flickr30k_prh_v3.py` → `results/flickr30k_prh_v3/flickr30k_axe_b_results.json` | `4/4` full rank in finite-world stress; `+30.3` to `+50.8` `RankMe` on real Flickr30k |
| **T12** (`finite_sample_mixture_prh_concentration`) | `BoundedScalingLaw6P` | `benchmarks/bench4_scaling_law_and_views.py` → `results/upstream_prh_proof_data/phase_grid.csv` (145 real GPU runs) | **−45 %** 320M extrapolation RMSE (`0.0156` vs `0.0284`) with 1 fewer parameter and strictly bounded `M → ∞` |
| Unpaired QAP filtering | `spectral_consensus_restarts` | `benchmarks/bench3_pairfree_consensus.py` → `results/axe_b/results_bench3.json` | **−64 %** mean FOSCTTM (`0.0251` vs `0.0696`) on controlled QAP restart benchmark |

---

## Honest Scope, Provenance & Limitations

- **Zero model checkpoints or datasets redistributed:** Only lightweight verified JSON/CSV metrics (`~110 KiB`) and reproducible scripts are included; Kaggle GPU runs download public checkpoints at runtime (see `THIRD_PARTY_LICENSES.md`).
- **Narrow-cone T→I hubness on `Granite-97m` under `ρ_b = 1.0`:** Documented explicitly in the paper and Figure 3 (`7.6%` T→I R@1 vs `27.7%` when symmetrically whitening `Granite-97m`); vanishes on wider-cone `Qwen3-Embedding` (`47.2%–50.7%` T→I R@1 under `ρ_b = 1.0`).
- **Holdout `SEED=42` split vs Karpathy split:** DINOv3 scaling runs use a deterministic leakage-free `SEED=42` holdout split of Flickr30k (`1,000` test images / `5,000` captions); Karpathy test scores are intentionally omitted because Karpathy test images overlap with the `SEED=42` training set.
- **Excluded exploratory field in raw v4 JSON:** `results/flickr30k_prh_v4/flickr30k_axe_b_results.json` is preserved verbatim from Kaggle (matching its raw checksum); its exploratory `pairfree_consensus_audit` diagnostic key was explicitly excluded from the paper (all pair-free claims rely solely on `results/axe_b/results_bench3.json`).
- **AI-assistance disclosure:** Code, proofs, benchmarks, and documentation were produced in a human–AI collaborative workflow directed and audited by Romain Kocupyr using OpenAI GPT-6.3 Astra (Codex), Google Gemini 4 Neon (Antigravity), and Anthropic Claude Opus 5.5 (Claude desktop).

## Citation & License

Licensed under **Apache-2.0** (`LICENSE`), with MIT-licensed upstream CSV data from `galilai-group/prh-proof` preserved in `THIRD_PARTY_LICENSES.md`. See [`CITATION.cff`](CITATION.cff). Contact details available via GitHub Issues on this repository or ORCID [`0009-0004-3798-8232`](https://orcid.org/0009-0004-3798-8232).
