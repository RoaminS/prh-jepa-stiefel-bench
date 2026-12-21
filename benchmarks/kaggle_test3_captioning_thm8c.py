#!/usr/bin/env python3
"""Clean Fast ~25-min Kaggle GPU Runner — TEST 3 ONLY (Zero-Shot Image Captioning on 1,000 Real Flickr30k Images).

Fixes the `transformers 5.x` ThreadPoolExecutor `meta tensor` race condition by running
each arm in its own isolated OS subprocess (`CUDA_VISIBLE_DEVICES=0` / `CUDA_VISIBLE_DEVICES=1`)
loading pre-extracted embeddings from `/tmp/t3_cache.pt`!

Compares 4 identical text-only `distilgpt2` decoders (NEVER see a single image during training!):
  1. `no_noise`          : h_in = h_txt
  2. `lecun_iso_mean`    : h_in = c_mean * h_txt + sqrt(1 - c_mean^2) * eps
  3. `lecun_iso_rms`     : h_in = c_rms  * h_txt + sqrt(1 - c_rms^2)  * eps
  4. `thm8c_anisotropic` : h_in = h_txt @ S_shrink^T + eps @ S_noise_sqrt^T  (Lean-certified Thm 8c!)

Copyright 2026 Romain Kocupyr — Apache-2.0.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _eig_and_oas(xc: torch.Tensor):
    x = xc.double()
    n, p = x.shape
    S = (x.T @ x) / max(n, 1)
    trS = torch.trace(S)
    evals, evecs = torch.linalg.eigh(0.5 * (S + S.T))
    return evals, evecs, float((trS / p).item())


def _shrunk_whiteners(evals: torch.Tensor, evecs: torch.Tensor, mean_var: float, rho: float):
    ev = ((1.0 - rho) * evals + rho * mean_var).clamp_min(1e-8)
    W = (evecs @ torch.diag(ev.rsqrt()) @ evecs.T).float()
    return W


def fit_whitened_stiefel(img_rep: torch.Tensor, txt_single: torch.Tensor, img_unique: torch.Tensor, rho: float = 0.05) -> dict:
    mu_a = img_unique.float().mean(0)
    mu_b = txt_single.float().mean(0)
    eva_a, vec_a, mv_a = _eig_and_oas(img_unique.float() - mu_a)
    eva_b, vec_b, mv_b = _eig_and_oas(txt_single.float() - mu_b)
    Wa = _shrunk_whiteners(eva_a, vec_a, mv_a, rho)
    Wb = _shrunk_whiteners(eva_b, vec_b, mv_b, rho)
    za = (img_rep.float() - mu_a) @ Wa
    zb = (txt_single.float() - mu_b) @ Wb
    u, s, vt = torch.linalg.svd((za.double().T @ zb.double()) / len(za), full_matrices=False)
    Q = (u @ vt).float()
    return {
        "mu_a": mu_a.cpu(), "mu_b": mu_b.cpu(), "Wa": Wa.cpu(), "Wb": Wb.cpu(),
        "Q": Q.cpu(), "sigma": s.float().clamp(0.0, 0.995).cpu(), "U_b": vt.T.float().cpu(),
    }


def build_conditioning_operators(sigma: torch.Tensor, U_b: torch.Tensor) -> dict:
    s = sigma.float().clamp(0.0, 0.995)
    return {
        "c_mean": float(s.mean().item()),
        "c_rms": float(torch.sqrt((s * s).mean()).item()),
        "S_shrink": (U_b @ torch.diag(s) @ U_b.T).float(),
        "S_noise_sqrt": (U_b @ torch.diag(torch.sqrt((1.0 - s * s).clamp_min(1e-5))) @ U_b.T).float(),
    }


class PrefixCaptionDecoder(nn.Module):
    def __init__(self, gpt2_model: nn.Module, emb_dim: int = 384, n_prefix: int = 8):
        super().__init__()
        self.gpt2 = gpt2_model
        self.hidden_size = int(gpt2_model.config.n_embd)
        self.n_prefix = int(n_prefix)
        self.prefix_mlp = nn.Sequential(
            nn.Linear(emb_dim, self.hidden_size),
            nn.GELU(),
            nn.LayerNorm(self.hidden_size),
            nn.Linear(self.hidden_size, self.n_prefix * self.hidden_size),
        )

    def _prefix_embeds(self, h: torch.Tensor) -> torch.Tensor:
        return self.prefix_mlp(h.float()).view(h.shape[0], self.n_prefix, self.hidden_size)

    def forward(self, h: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor):
        B = input_ids.shape[0]
        pref = self._prefix_embeds(h)
        tok_emb = self.gpt2.transformer.wte(input_ids)
        inputs_embeds = torch.cat([pref.to(tok_emb.dtype), tok_emb], dim=1)
        pref_mask = torch.ones((B, self.n_prefix), dtype=attention_mask.dtype, device=attention_mask.device)
        full_mask = torch.cat([pref_mask, attention_mask], dim=1)
        pref_labels = torch.full((B, self.n_prefix), -100, dtype=labels.dtype, device=labels.device)
        full_labels = torch.cat([pref_labels, labels], dim=1)
        return self.gpt2(inputs_embeds=inputs_embeds, attention_mask=full_mask, labels=full_labels)

    @torch.no_grad()
    def generate_captions(self, h: torch.Tensor, tokenizer, max_new_tokens: int = 24) -> list[str]:
        self.eval()
        device = next(self.parameters()).device
        h = h.to(device)
        B = h.shape[0]
        pref = self._prefix_embeds(h)
        bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
        seq = torch.full((B, 1), bos_id, dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        for _ in range(max_new_tokens):
            tok_emb = self.gpt2.transformer.wte(seq)
            full_emb = torch.cat([pref.to(tok_emb.dtype), tok_emb], dim=1)
            logits = self.gpt2(inputs_embeds=full_emb).logits[:, -1, :]
            next_tok = logits.argmax(dim=-1)
            next_tok = torch.where(finished, torch.full_like(next_tok, tokenizer.eos_token_id), next_tok)
            seq = torch.cat([seq, next_tok.unsqueeze(1)], dim=1)
            finished = finished | (next_tok == tokenizer.eos_token_id)
            if bool(finished.all()):
                break
        return [re.sub(r"\s+", " ", tokenizer.decode(row.tolist(), skip_special_tokens=True).strip()) for row in seq[:, 1:]]


def caption_unigram_f1(pred: str, refs: list[str]) -> float:
    p_toks = re.findall(r"[a-z0-9]+", pred.lower())
    if not p_toks:
        return 0.0
    p_cnt = Counter(p_toks)
    best = 0.0
    for r in refs:
        r_toks = re.findall(r"[a-z0-9]+", r.lower())
        if not r_toks:
            continue
        ov = sum((p_cnt & Counter(r_toks)).values())
        if ov > 0:
            prec, rec = ov / len(p_toks), ov / len(r_toks)
            best = max(best, 2 * prec * rec / (prec + rec))
    return best


def run_worker_arm(cache_path: Path, mode: str, out_json: Path, epochs: int = 3, batch_size: int = 128, lr: float = 2e-4) -> None:
    """Runs inside its own isolated OS process on cuda:0 (mapped via CUDA_VISIBLE_DEVICES)."""
    from sentence_transformers import SentenceTransformer
    from transformers import AutoModelForCausalLM, AutoTokenizer

    data = torch.load(str(cache_path), map_location="cpu", weights_only=False)
    h_txt_train = data["h_txt_train"]
    train_captions = data["train_captions"]
    h_img_test = data["h_img_test"]
    test_captions_5 = data["test_captions_5"]
    cond_ops = data["cond_ops"]

    torch.manual_seed(42)
    np.random.seed(42)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained("distilgpt2")
    tok.pad_token = tok.eos_token
    gpt2 = AutoModelForCausalLM.from_pretrained("distilgpt2", low_cpu_mem_usage=False)
    model = PrefixCaptionDecoder(gpt2, emb_dim=h_txt_train.shape[1], n_prefix=8).to(dev)

    bos = tok.bos_token or tok.eos_token
    eos = tok.eos_token
    enc_tr = tok([f"{bos}{c}{eos}" for c in train_captions], padding=True, truncation=True, max_length=40, return_tensors="pt")
    ids_tr, mask_tr = enc_tr["input_ids"], enc_tr["attention_mask"]
    N = len(train_captions)

    c_mean = cond_ops["c_mean"]
    c_rms = cond_ops["c_rms"]
    S_shrink_T = cond_ops["S_shrink"].T.to(dev)
    S_noise_T = cond_ops["S_noise_sqrt"].T.to(dev)

    def _cond(hb: torch.Tensor) -> torch.Tensor:
        if mode == "no_noise":
            return hb
        eps = torch.randn_like(hb)
        if mode == "lecun_iso_mean":
            return c_mean * hb + math.sqrt(max(1.0 - c_mean * c_mean, 1e-5)) * eps
        if mode == "lecun_iso_rms":
            return c_rms * hb + math.sqrt(max(1.0 - c_rms * c_rms, 1e-5)) * eps
        if mode == "thm8c_anisotropic":
            return hb @ S_shrink_T + eps @ S_noise_T
        raise ValueError(mode)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * math.ceil(N / batch_size)))
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda"))

    t0 = time.time()
    model.train()
    last_loss = 0.0
    for ep in range(epochs):
        perm = torch.randperm(N)
        ep_loss, n_b = 0.0, 0
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            hb = _cond(h_txt_train[idx].to(dev, non_blocking=True))
            ib = ids_tr[idx].to(dev, non_blocking=True)
            mb = mask_tr[idx].to(dev, non_blocking=True)
            lb = ib.masked_fill(mb == 0, -100)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev.type == "cuda")):
                loss = model(hb, ib, mb, lb).loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            ep_loss += float(loss.item())
            n_b += 1
        last_loss = ep_loss / max(n_b, 1)
        print(f"[T3:{mode}] ep {ep+1}/{epochs} | train_loss={last_loss:.4f} | {(time.time()-t0)/60:.1f}m", flush=True)

    # Zero-shot evaluation on ALL 1,000 x 5 = 5,000 unseen real Flickr30k test image-caption pairs
    model.eval()
    flat_h, flat_caps = [], []
    for img_i, refs in enumerate(test_captions_5):
        for r in refs:
            flat_h.append(h_img_test[img_i])
            flat_caps.append(r)
    flat_h_t = torch.stack(flat_h, dim=0)
    enc_te = tok([f"{bos}{c}{eos}" for c in flat_caps], padding=True, truncation=True, max_length=40, return_tensors="pt")
    ids_te, mask_te = enc_te["input_ids"], enc_te["attention_mask"]

    total_nll, total_toks = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(flat_caps), batch_size):
            hb = flat_h_t[i : i + batch_size].to(dev)
            ib = ids_te[i : i + batch_size].to(dev)
            mb = mask_te[i : i + batch_size].to(dev)
            lb = ib.masked_fill(mb == 0, -100)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev.type == "cuda")):
                out = model(hb, ib, mb, lb)
            n_tok = int((lb[:, 1:] != -100).sum().item())
            total_nll += float(out.loss.item()) * n_tok
            total_toks += n_tok

    zs_ce = total_nll / max(total_toks, 1)
    zs_ppl = math.exp(min(zs_ce, 20.0))

    n_gen = min(200, len(test_captions_5))
    gen_caps = []
    for i in range(0, n_gen, 64):
        gen_caps.extend(model.generate_captions(h_img_test[i : i + 64], tok, max_new_tokens=22))

    del model, gpt2
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    granite = SentenceTransformer("ibm-granite/granite-embedding-97m-multilingual-r2", device=str(dev))
    gen_emb = F.normalize(granite.encode(gen_caps, batch_size=128, convert_to_tensor=True, normalize_embeddings=False, show_progress_bar=False).float().cpu(), dim=1)
    f1s, sem_maxs, sem_means = [], [], []
    for i in range(n_gen):
        refs = test_captions_5[i]
        f1s.append(caption_unigram_f1(gen_caps[i], refs))
        ref_emb = F.normalize(granite.encode(refs, batch_size=32, convert_to_tensor=True, normalize_embeddings=False, show_progress_bar=False).float().cpu(), dim=1)
        sims = (gen_emb[i : i + 1] @ ref_emb.T).squeeze(0)
        sem_maxs.append(float(sims.max().item()))
        sem_means.append(float(sims.mean().item()))

    res = {
        "mode": mode,
        "train_loss_final": round(last_loss, 4),
        "zero_shot_ce_5000": round(zs_ce, 4),
        "zero_shot_ppl_5000": round(zs_ppl, 2),
        "gen200_granite_cos_max": round(float(np.mean(sem_maxs)), 4),
        "gen200_granite_cos_mean": round(float(np.mean(sem_means)), 4),
        "gen200_unigram_f1": round(float(np.mean(f1s)), 4),
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "sample_20_captions": gen_caps[:20],
    }
    out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"[DONE T3:{mode}] ZS-CE={res['zero_shot_ce_5000']:.4f} | PPL={res['zero_shot_ppl_5000']:.2f} | SemCos={res['gen200_granite_cos_max']:.4f} | UniF1={res['gen200_unigram_f1']:.4f}", flush=True)


def run_self_test() -> None:
    torch.manual_seed(0)
    Z = torch.randn(300, 16)
    img = torch.cat([Z, 2.0 * torch.randn(300, 48)], dim=1)
    txt = torch.cat([0.85 * Z + 0.4 * torch.randn(300, 16), 0.25 * torch.randn(300, 16)], dim=1)
    ad = fit_whitened_stiefel(img, txt, img, rho=0.05)
    ops = build_conditioning_operators(ad["sigma"], ad["U_b"])
    cov_err = float((ops["S_shrink"] @ ops["S_shrink"].T + ops["S_noise_sqrt"] @ ops["S_noise_sqrt"].T - torch.eye(32)).abs().max().item())
    assert cov_err < 1e-4, cov_err
    print(f"kaggle_test3_captioning_only self-test PASS (cov_err={cov_err:.1e}, c_mean={ops['c_mean']:.3f}, c_rms={ops['c_rms']:.3f})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    on_kaggle = Path("/kaggle/working").exists()
    ap.add_argument("--work-dir", type=Path, default=Path("/tmp/prh_t3") if on_kaggle else Path("./prh_t3"))
    ap.add_argument("--out-dir", type=Path, default=Path("/kaggle/working/t3_outputs") if on_kaggle else Path("./t3_outputs"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--worker-mode", type=str, default=None)
    ap.add_argument("--cache-path", type=Path, default=None)
    ap.add_argument("--worker-out", type=Path, default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.worker_mode is not None:
        run_worker_arm(args.cache_path, args.worker_mode, args.worker_out, epochs=args.epochs)
        return

    t_boot = time.time()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "transformers>=4.48", "sentence-transformers>=3.3", "huggingface_hub"], check=True)
    assert torch.cuda.is_available()
    n_gpus = torch.cuda.device_count()
    print(f"[BOOT T3] GPUs={n_gpus} ({torch.cuda.get_device_name(0)})", flush=True)

    # 1. Fetch Flickr30k
    flickr_dir = args.work_dir / "flickr30k"
    if not (flickr_dir / "flickr30k-images").exists():
        flickr_dir.mkdir(parents=True, exist_ok=True)
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id="nlphuji/flickr30k", repo_type="dataset", local_dir=str(flickr_dir), allow_patterns=["flickr_annotations_30k.csv", "flickr30k-images.zip"])
        zp = flickr_dir / "flickr30k-images.zip"
        if zp.exists():
            subprocess.run(["unzip", "-q", str(zp), "-d", str(flickr_dir)], check=True)
            zp.unlink(missing_ok=True)

    splits = {"train": [], "test": []}
    with (flickr_dir / "flickr_annotations_30k.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sp = row["split"].strip()
            if sp not in splits:
                continue
            p = flickr_dir / "flickr30k-images" / row["filename"].strip()
            try:
                caps = [str(c).strip() for c in ast.literal_eval(row["raw"]) if str(c).strip()]
            except Exception:
                caps = [row["raw"].strip()]
            if p.exists() and caps:
                splits[sp].append((p, caps[:5]))
    print(f"[DATA] train={len(splits['train'])}, test={len(splits['test'])}", flush=True)

    # 2. Extract frozen DINOv2-base (768D) + Granite-97m (384D)
    from PIL import Image
    from sentence_transformers import SentenceTransformer
    from transformers import AutoImageProcessor, AutoModel, AutoTokenizer, AutoModelForCausalLM

    # Pre-download distilgpt2 once before spawning isolated subprocesses!
    _ = AutoTokenizer.from_pretrained("distilgpt2")
    _ = AutoModelForCausalLM.from_pretrained("distilgpt2", low_cpu_mem_usage=False)

    all_paths = [p for p, _ in splits["train"]] + [p for p, _ in splits["test"]]
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    vmodel = AutoModel.from_pretrained("facebook/dinov2-base").to("cuda:0").eval()
    embs = []
    with torch.no_grad():
        for i in range(0, len(all_paths), 128):
            imgs = [Image.open(p).convert("RGB") for p in all_paths[i : i + 128]]
            inp = proc(images=imgs, return_tensors="pt").to("cuda:0")
            with torch.amp.autocast("cuda", dtype=torch.float16):
                embs.append(vmodel(**inp).last_hidden_state[:, 0].float().cpu())
    del vmodel
    torch.cuda.empty_cache()
    img_all = torch.cat(embs, dim=0)
    n_tr = len(splits["train"])
    img_tr, img_te = img_all[:n_tr], img_all[n_tr:]

    tr_caps_flat = [c for _, caps in splits["train"] for c in caps]
    tr_counts = [len(caps) for _, caps in splits["train"]]
    granite = SentenceTransformer("ibm-granite/granite-embedding-97m-multilingual-r2", device="cuda:0")
    txt_tr_single = granite.encode(tr_caps_flat, batch_size=256, convert_to_tensor=True, normalize_embeddings=False, show_progress_bar=False).float().cpu()
    del granite
    torch.cuda.empty_cache()

    img_tr_rep = torch.repeat_interleave(img_tr, torch.tensor(tr_counts, dtype=torch.long), dim=0)
    ad = fit_whitened_stiefel(img_tr_rep, txt_tr_single, img_tr, rho=0.05)
    h_txt_train = (txt_tr_single - ad["mu_b"]) @ ad["Wb"]
    h_img_test = (img_te - ad["mu_a"]) @ ad["Wa"] @ ad["Q"]
    cond_ops = build_conditioning_operators(ad["sigma"], ad["U_b"])
    s_np = ad["sigma"].numpy()
    aniso = round(float(s_np[:10].mean() / max(s_np[-32:].mean(), 1e-6)), 2)

    cache_path = args.work_dir / "t3_cache.pt"
    torch.save({
        "h_txt_train": h_txt_train,
        "train_captions": tr_caps_flat,
        "h_img_test": h_img_test,
        "test_captions_5": [caps for _, caps in splits["test"]],
        "cond_ops": cond_ops,
    }, str(cache_path))
    print(f"[CACHE] Saved {cache_path} | single-caption aniso={aniso}x | c_mean={cond_ops['c_mean']:.4f} | c_rms={cond_ops['c_rms']:.4f}", flush=True)

    # 3. Launch 4 arms in isolated OS subprocesses (2 in parallel across GPU 0 & GPU 1 -> 0 meta-tensor race!)
    modes = ["no_noise", "lecun_iso_mean", "lecun_iso_rms", "thm8c_anisotropic"]
    pairs = [modes[:2], modes[2:]] if n_gpus >= 2 else [[m] for m in modes]
    t3_results = []
    for pair in pairs:
        procs = []
        for gi, m in enumerate(pair):
            out_j = args.out_dir / f"t3_{m}.json"
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gi)
            cmd = [
                sys.executable, "-u", __file__,
                "--worker-mode", m, "--cache-path", str(cache_path),
                "--worker-out", str(out_j), "--epochs", str(args.epochs),
            ]
            print(f"[SPAWN GPU {gi}] {m}", flush=True)
            procs.append((m, out_j, subprocess.Popen(cmd, env=env)))
        for m, out_j, proc_h in procs:
            rc = proc_h.wait()
            assert rc == 0 and out_j.exists(), f"Worker {m} failed with rc={rc}"
            t3_results.append(json.loads(out_j.read_text()))

    # 4. Write clean Markdown & JSON report + SHA-256
    side_by_side = []
    for i in range(min(20, len(splits["test"]))):
        row = {"img_idx": i, "filename": splits["test"][i][0].name, "human_ref": splits["test"][i][1][0]}
        for r in t3_results:
            row[r["mode"]] = r["sample_20_captions"][i]
        side_by_side.append(row)

    summary = {
        "total_elapsed_min": round((time.time() - t_boot) / 60.0, 2),
        "single_caption_anisotropy": aniso,
        "c_mean": round(cond_ops["c_mean"], 4),
        "c_rms": round(cond_ops["c_rms"], 4),
        "results": [{k: v for k, v in r.items() if k != "sample_20_captions"} for r in t3_results],
        "side_by_side_20": side_by_side,
    }
    (args.out_dir / "test3_captioning_results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    lines = [
        "# Test 3 — Légendage d’Images Zero-Shot sur 1 000 Vraies Images Flickr30k (Thm 8c vs LeCun)",
        "",
        f"- **Durée totale GPU :** `{summary['total_elapsed_min']} min` · **Anisotropie modale :** **`{aniso}×`** (`c_mean={summary['c_mean']}`, `c_rms={summary['c_rms']}`)",
        "- **Protocole strict :** 4 décodeurs `distilgpt2` identiques entraînés 3 époques **uniquement sur texte** (145 000 légendes, **0 image vue**), puis testés zero-shot sur les 1 000 images de test Flickr30k traduites depuis DINOv2-Base via Stiefel.",
        "",
        "| Conditionnement texte-seul | Zero-Shot CE (↓) | Zero-Shot PPL (↓) | Cosine Granite max (↑) | Cosine Granite mean (↑) | Unigram F1 (↑) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in t3_results:
        lines.append(
            f"| `{r['mode']}` | **{r['zero_shot_ce_5000']:.4f}** | **{r['zero_shot_ppl_5000']:.2f}** | "
            f"{r['gen200_granite_cos_max']:.4f} | {r['gen200_granite_cos_mean']:.4f} | {r['gen200_unigram_f1']:.4f} |"
        )
    lines += ["", "## Exemples côte à côte (images jamais vues à l’entraînement)", ""]
    for s in side_by_side[:10]:
        lines.append(f"- **`{s['filename']}`** *(Humain : {s['human_ref']})*")
        lines.append(f"  - `no_noise`: {s['no_noise']}")
        lines.append(f"  - `lecun_iso_mean`: {s['lecun_iso_mean']}")
        lines.append(f"  - `lecun_iso_rms`: {s['lecun_iso_rms']}")
        lines.append(f"  - **`thm8c_anisotropic`**: {s['thm8c_anisotropic']}")
    (args.out_dir / "TEST3_CAPTIONING_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    sha_lines = []
    for f in sorted(args.out_dir.rglob("*")):
        if f.is_file() and f.name != "SHA256_test3.txt":
            sha_lines.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(args.out_dir)}")
    (args.out_dir / "SHA256_test3.txt").write_text("\n".join(sha_lines) + "\n")
    print(f"[COMPLETE T3] Saved report & SHA-256 to {args.out_dir} in {summary['total_elapsed_min']} min!", flush=True)


if __name__ == "__main__":
    main()
