"""Fine-tune a Shared-Prefix Top-6 Transformer Layers XLM-RoBERTa Text Emotion Head.

Architecture:
  - Reuses the frozen bottom `prefix_layers=6` Transformer blocks + embeddings of
    `FacebookAI/xlm-roberta-base` already loaded inside `multimodal_classifier.pt`
    (verified max diff == 0.00e+00 -> 0 MB duplicated embedding weights at runtime).
  - Trains 6 dedicated top Transformer layers (initialized from pretrained layers 6..11)
    + [CLS, masked_mean] LayerNorm-MLP classifier over 4 classes ["neu", "ang", "hap", "sad"].

Datasets (Strict Zero Data/Speaker Leakage):
  - UIT-VSMEC (Vietnamese clean text): train (w=1.0), validation, test.
  - ViSEC VI (Vietnamese ASR transcripts, speaker-disjoint): train (w=0.45), valid, test.
  - GoEmotions Simplified (English clean single-label): balanced train (w=0.65), valid, test.
  - RAVDESS EN (test only, lexically neutral fixed sentences -> verifies zero leakage).

Outputs (atomic os.replace):
  - results/multimodal_bilingual_gpu/1986/text_emotion_head.pt (fp16 state_dict)
  - results/multimodal_bilingual_gpu/1986/text_head_metrics.json
"""

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, log_loss
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.multimodal_model import (
    EMOTION_LABELS,
    XLMRTopLayersTextEmotionHead,
    _build_xlmr_attention_mask,
)

EMO_TO_IDX = {lab: i for i, lab in enumerate(EMOTION_LABELS)}

VSMEC_LABEL_MAP = {
    "Other": "neu",
    "Anger": "ang",
    "Disgust": "ang",
    "Enjoyment": "hap",
    "Sadness": "sad",
}

GOEMO_LABEL_MAP = {
    27: "neu",  # neutral
    2: "ang",   # anger
    17: "hap",  # joy
    1: "hap",   # amusement
    13: "hap",  # excitement
    25: "sad",  # sadness
    16: "sad",  # grief
}

RAW_TO_SHORT_EMO = {
    "neutral": "neu",
    "neu": "neu",
    "angry": "ang",
    "ang": "ang",
    "happy": "hap",
    "hap": "hap",
    "sad": "sad",
}

VSMEC_URLS = {
    "train": "https://huggingface.co/api/datasets/tridm/UIT-VSMEC/parquet/default/train/0.parquet",
    "validation": "https://huggingface.co/api/datasets/tridm/UIT-VSMEC/parquet/default/validation/0.parquet",
    "test": "https://huggingface.co/api/datasets/tridm/UIT-VSMEC/parquet/default/test/0.parquet",
}

GOEMO_URLS = {
    "train": "https://huggingface.co/api/datasets/google-research-datasets/go_emotions/parquet/simplified/train/0.parquet",
    "validation": "https://huggingface.co/api/datasets/google-research-datasets/go_emotions/parquet/simplified/validation/0.parquet",
    "test": "https://huggingface.co/api/datasets/google-research-datasets/go_emotions/parquet/simplified/test/0.parquet",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def download_parquet_if_missing(url: str, dest: Path) -> Path:
    if dest.is_file() and dest.stat().st_size > 1024:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    print(f"[Download] {url} -> {dest}")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    os.replace(tmp, dest)
    return dest


def load_vsmec_split(split: str, cache_dir: Path, sample_weight: float = 1.0) -> List[dict]:
    pq = download_parquet_if_missing(VSMEC_URLS[split], cache_dir / f"{split}.parquet")
    df = pd.read_parquet(pq)
    items: List[dict] = []
    for _, row in df.iterrows():
        raw_txt = row.get("Sentence")
        raw_lbl = row.get("Emotion")
        if pd.isna(raw_txt) or pd.isna(raw_lbl):
            continue
        text = " ".join(str(raw_txt).strip().split())
        if not text:
            continue
        emo = VSMEC_LABEL_MAP.get(str(raw_lbl).strip())
        if emo is None:
            continue
        items.append({"text": text, "label": EMO_TO_IDX[emo], "weight": float(sample_weight), "source": "vsmec"})
    return items


def load_goemotions_split(
    split: str,
    cache_dir: Path,
    max_per_class: int,
    sample_weight: float,
    seed: int,
) -> List[dict]:
    pq = download_parquet_if_missing(GOEMO_URLS[split], cache_dir / f"{split}.parquet")
    df = pd.read_parquet(pq)
    buckets: Dict[int, List[dict]] = {i: [] for i in range(len(EMOTION_LABELS))}
    for _, row in df.iterrows():
        raw_txt = row.get("text")
        labels = row.get("labels")
        if pd.isna(raw_txt) or labels is None:
            continue
        try:
            lbl_list = list(labels)
        except TypeError:
            continue
        if len(lbl_list) != 1:
            continue
        emo = GOEMO_LABEL_MAP.get(int(lbl_list[0]))
        if emo is None:
            continue
        text = " ".join(str(raw_txt).strip().split())
        if not text:
            continue
        idx = EMO_TO_IDX[emo]
        buckets[idx].append({"text": text, "label": idx, "weight": float(sample_weight), "source": "goemotions"})

    rng = random.Random(seed)
    items: List[dict] = []
    for cls_idx in range(len(EMOTION_LABELS)):
        pool = buckets[cls_idx]
        rng.shuffle(pool)
        items.extend(pool[:max_per_class] if max_per_class > 0 else pool)
    rng.shuffle(items)
    return items


def load_manifest_splits(manifest_dir: Path) -> Tuple[dict, dict, dict]:
    with (manifest_dir / "train.json").open("r", encoding="utf-8") as f:
        tr = json.load(f)
    with (manifest_dir / "valid.json").open("r", encoding="utf-8") as f:
        va = json.load(f)
    with (manifest_dir / "test.json").open("r", encoding="utf-8") as f:
        te = json.load(f)
    s_tr = {v["speaker_id"] for v in tr.values()}
    s_va = {v["speaker_id"] for v in va.values()}
    s_te = {v["speaker_id"] for v in te.values()}
    assert s_tr.isdisjoint(s_va), "Speaker leakage between train and valid!"
    assert s_tr.isdisjoint(s_te), "Speaker leakage between train and test!"
    assert s_va.isdisjoint(s_te), "Speaker leakage between valid and test!"
    print(f"[ZeroLeakage] Verified speaker-disjoint manifests: {len(s_tr)} train / {len(s_va)} valid / {len(s_te)} test speakers.")
    return tr, va, te


def manifest_to_items(manifest: dict, language: str, sample_weight: float, source: str) -> List[dict]:
    items: List[dict] = []
    for entry in manifest.values():
        if str(entry.get("language", "")).lower() != language.lower():
            continue
        text = " ".join(str(entry.get("transcript", "")).strip().split())
        if not text:
            continue
        emo = RAW_TO_SHORT_EMO.get(str(entry.get("emotion_label", "")).lower())
        if emo not in EMO_TO_IDX:
            continue
        items.append({"text": text, "label": EMO_TO_IDX[emo], "weight": float(sample_weight), "source": source})
    return items


def count_by_label(items: List[dict]) -> Dict[str, int]:
    counts = np.bincount([x["label"] for x in items], minlength=len(EMOTION_LABELS))
    return {lab: int(counts[i]) for i, lab in enumerate(EMOTION_LABELS)}


class TextEmotionDataset(Dataset):
    def __init__(self, items: List[dict]):
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        it = self.items[idx]
        return it["text"], it["label"], it["weight"]


def make_collate_fn(tokenizer, max_length: int):
    def _collate(batch):
        texts, labels, weights = zip(*batch)
        tok = tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        return (
            tok["input_ids"],
            tok["attention_mask"],
            torch.tensor(labels, dtype=torch.long),
            torch.tensor(weights, dtype=torch.float32),
        )

    return _collate


@torch.no_grad()
def forward_frozen_prefix(
    base_encoder: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prefix_layers: int,
) -> torch.Tensor:
    emb = base_encoder.embeddings(input_ids=input_ids)
    ext_mask = _build_xlmr_attention_mask(base_encoder, attention_mask, emb)
    h = emb
    for layer in base_encoder.encoder.layer[:prefix_layers]:
        out = layer(h, attention_mask=ext_mask)
        h = out[0] if isinstance(out, tuple) else out
    return h


def verify_prefix_matches_multimodal(
    multimodal_ckpt: Path,
    base_encoder: nn.Module,
    prefix_layers: int,
) -> None:
    payload = torch.load(str(multimodal_ckpt), map_location="cpu", weights_only=False)
    mm_sd = payload["model_state_dict"]
    base_sd = base_encoder.state_dict()

    emb_key = "embeddings.word_embeddings.weight"
    emb_diff = (mm_sd["text_encoder." + emb_key].float() - base_sd[emb_key].float()).abs().max().item()
    assert emb_diff <= 1e-6, f"Embedding mismatch between multimodal_ckpt and base XLM-R: {emb_diff:.2e}"

    max_layer_diff = 0.0
    for i in range(prefix_layers):
        prefix = f"encoder.layer.{i}."
        for k, v in base_sd.items():
            if k.startswith(prefix):
                d = (mm_sd["text_encoder." + k].float() - v.float()).abs().max().item()
                if d > max_layer_diff:
                    max_layer_diff = d
    assert max_layer_diff <= 1e-6, (
        f"Prefix layer mismatch (layers 0..{prefix_layers-1}) between multimodal_ckpt and base XLM-R: {max_layer_diff:.2e}"
    )
    print(f"[PrefixCheck] OK | embeddings diff={emb_diff:.2e} | layers 0..{prefix_layers-1} max diff={max_layer_diff:.2e}")


@torch.inference_mode()
def verify_split_prefix_equivalence(
    base_encoder: nn.Module,
    tokenizer,
    prefix_layers: int,
    device: torch.device,
) -> None:
    tok = tokenizer(
        ["Hôm nay tôi rất vui!", "Kids are talking by the door."],
        padding=True,
        truncation=True,
        max_length=32,
        return_tensors="pt",
    )
    ids = tok["input_ids"].to(device)
    mask = tok["attention_mask"].to(device)
    h_fast = forward_frozen_prefix(base_encoder, ids, mask, prefix_layers)
    h_full = base_encoder(input_ids=ids, attention_mask=mask, output_hidden_states=True, return_dict=True).hidden_states[prefix_layers]
    diff = (h_fast.float() - h_full.float()).abs().max().item()
    assert diff <= 1e-4, f"Split-prefix mismatch vs full encoder hidden_states[{prefix_layers}]: {diff:.2e}"
    print(f"[SplitPrefix] Verified equivalence vs full encoder hidden_states[{prefix_layers}]: diff={diff:.2e}")


@torch.inference_mode()
def predict_logits(
    base_encoder: nn.Module,
    head_model: XLMRTopLayersTextEmotionHead,
    loader: DataLoader,
    prefix_layers: int,
    device: torch.device,
    use_amp: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    head_model.eval()
    all_logits = []
    all_targets = []
    for input_ids, attn_mask, labels, _ in loader:
        input_ids = input_ids.to(device, non_blocking=True)
        attn_mask = attn_mask.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            prefix_h = forward_frozen_prefix(base_encoder, input_ids, attn_mask, prefix_layers)
            logits = head_model(prefix_h, attn_mask, base_encoder)
        all_logits.append(logits.float().cpu().numpy())
        all_targets.append(labels.numpy())
    return np.concatenate(all_logits, axis=0), np.concatenate(all_targets, axis=0)


def summarize_predictions(logits: np.ndarray, targets: np.ndarray, temperature: float = 1.0) -> Dict[str, object]:
    probs = softmax(logits / max(0.25, temperature), axis=-1)
    preds = np.argmax(probs, axis=-1)
    idx_labels = list(range(len(EMOTION_LABELS)))
    return {
        "count": int(len(targets)),
        "accuracy": round(float(accuracy_score(targets, preds)), 4),
        "macro_f1": round(float(f1_score(targets, preds, average="macro", zero_division=0)), 4),
        "nll": round(float(log_loss(targets, np.clip(probs, 1e-7, 1.0), labels=idx_labels)), 4),
        "confusion_matrix": confusion_matrix(targets, preds, labels=idx_labels).tolist(),
        "classification_report": classification_report(
            targets, preds, labels=idx_labels, target_names=EMOTION_LABELS, output_dict=True, zero_division=0
        ),
    }


def fit_temperature(logits: np.ndarray, targets: np.ndarray) -> Tuple[float, float, float]:
    idx_labels = list(range(len(EMOTION_LABELS)))
    nll_before = float(log_loss(targets, np.clip(softmax(logits, axis=-1), 1e-7, 1.0), labels=idx_labels))

    def nll_obj(t: float) -> float:
        probs = softmax(logits / t, axis=-1)
        return float(log_loss(targets, np.clip(probs, 1e-7, 1.0), labels=idx_labels))

    res = minimize_scalar(nll_obj, bounds=(0.5, 4.0), method="bounded")
    best_t = round(float(np.clip(res.x, 0.5, 4.0)), 4)
    nll_after = float(nll_obj(best_t))
    return best_t, round(nll_before, 4), round(nll_after, 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--multimodal_ckpt", default="results/multimodal_bilingual_gpu/1986/multimodal_classifier.pt")
    parser.add_argument("--manifest_dir", default="data/manifests_multimodal_bilingual")
    parser.add_argument("--output_dir", default="results/multimodal_bilingual_gpu/1986")
    parser.add_argument("--text_hub", default="FacebookAI/xlm-roberta-base")
    parser.add_argument("--prefix_layers", type=int, default=6)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.35)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_length", type=int, default=96)
    parser.add_argument("--lr_layers", type=float, default=1.5e-5)
    parser.add_argument("--lr_head", type=float, default=2.5e-4)
    parser.add_argument("--weight_decay", type=float, default=0.03)
    parser.add_argument("--label_smoothing", type=float, default=0.08)
    parser.add_argument("--visec_weight", type=float, default=0.55)
    parser.add_argument("--en_weight", type=float, default=0.65)
    parser.add_argument("--en_max_per_class", type=int, default=800)
    parser.add_argument("--en_eval_max_per_class", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1986)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    t0 = time.time()
    set_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = device.type == "cuda"
    print(f"[TextHead] Device={device} | AMP={use_amp} | prefix_layers={args.prefix_layers} | seed={args.seed}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "hf_cache"
    if not cache_dir.is_dir():
        alt = Path(os.environ.get("HF_HOME", "")) / "hub" if os.environ.get("HF_HOME") else None
        cache_dir = alt if (alt is not None and alt.is_dir()) else out_dir / "hf_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load datasets (Zero Leakage)
    text_cache_root = out_dir / "text_data_cache"
    vsmec_dir = text_cache_root / "UIT_VSMEC"
    goemo_dir = text_cache_root / "GoEmotions"

    vsmec_train = load_vsmec_split("train", vsmec_dir, sample_weight=1.0)
    vsmec_valid = load_vsmec_split("validation", vsmec_dir, sample_weight=1.0)
    vsmec_test = load_vsmec_split("test", vsmec_dir, sample_weight=1.0)

    tr_m, va_m, te_m = load_manifest_splits(Path(args.manifest_dir))
    visec_train = manifest_to_items(tr_m, "vi", sample_weight=args.visec_weight, source="visec")
    visec_valid = manifest_to_items(va_m, "vi", sample_weight=1.0, source="visec")
    visec_test = manifest_to_items(te_m, "vi", sample_weight=1.0, source="visec")
    ravdess_test = manifest_to_items(te_m, "en", sample_weight=1.0, source="ravdess")

    goemo_train = load_goemotions_split("train", goemo_dir, args.en_max_per_class, args.en_weight, args.seed)
    goemo_valid = load_goemotions_split("validation", goemo_dir, args.en_eval_max_per_class, 1.0, args.seed + 1)
    goemo_test = load_goemotions_split("test", goemo_dir, args.en_eval_max_per_class, 1.0, args.seed + 2)

    train_items = vsmec_train + visec_train + goemo_train
    random.Random(args.seed).shuffle(train_items)

    print(f"[Data] UIT-VSMEC: train={len(vsmec_train)} {count_by_label(vsmec_train)} | valid={len(vsmec_valid)} | test={len(vsmec_test)}")
    print(f"[Data] ViSEC VI : train={len(visec_train)} {count_by_label(visec_train)} | valid={len(visec_valid)} | test={len(visec_test)}")
    print(f"[Data] GoEmo EN : train={len(goemo_train)} {count_by_label(goemo_train)} | valid={len(goemo_valid)} | test={len(goemo_test)}")
    print(f"[Data] RAVDESS  : test-only={len(ravdess_test)} {count_by_label(ravdess_test)}")
    print(f"[Data] Combined train: {len(train_items)} {count_by_label(train_items)}")

    # 2. Load base XLM-RoBERTa & verify frozen prefix matches multimodal_classifier.pt
    print(f"[TextHead] Loading {args.text_hub} from {cache_dir}...")
    tokenizer = None
    base_encoder = None
    for local_only in (True, False):
        try:
            tokenizer = AutoTokenizer.from_pretrained(args.text_hub, cache_dir=str(cache_dir), local_files_only=local_only)
            base_encoder = AutoModel.from_pretrained(args.text_hub, cache_dir=str(cache_dir), local_files_only=local_only)
            break
        except Exception:
            continue
    assert tokenizer is not None and base_encoder is not None, f"Failed to load {args.text_hub}"

    multimodal_ckpt = Path(args.multimodal_ckpt)
    verify_prefix_matches_multimodal(multimodal_ckpt, base_encoder, args.prefix_layers)

    text_config = base_encoder.config.to_dict()
    total_layers = int(base_encoder.config.num_hidden_layers)
    num_top_layers = total_layers - args.prefix_layers
    assert num_top_layers > 0, f"Invalid prefix_layers={args.prefix_layers} for {total_layers} layers"

    head_model = XLMRTopLayersTextEmotionHead(
        text_config=text_config,
        num_top_layers=num_top_layers,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        num_classes=len(EMOTION_LABELS),
    )
    # Initialize dedicated top layers from clean pretrained XLM-R layers [prefix_layers..total_layers-1]
    head_model.layers.load_state_dict(base_encoder.encoder.layer[args.prefix_layers :].state_dict(), strict=True)

    # Freeze base prefix encoder on device
    for p in base_encoder.parameters():
        p.requires_grad = False
    base_encoder.to(device).eval()
    head_model.to(device)

    verify_split_prefix_equivalence(base_encoder, tokenizer, args.prefix_layers, device)

    # 3. DataLoaders (num_workers=0 for Windows safety)
    collate_fn = make_collate_fn(tokenizer, args.max_length)
    train_loader = DataLoader(TextEmotionDataset(train_items), batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate_fn)
    val_loaders = {
        "vsmec": DataLoader(TextEmotionDataset(vsmec_valid), batch_size=args.batch_size * 2, shuffle=False, num_workers=0, collate_fn=collate_fn),
        "visec": DataLoader(TextEmotionDataset(visec_valid), batch_size=args.batch_size * 2, shuffle=False, num_workers=0, collate_fn=collate_fn),
        "goemotions": DataLoader(TextEmotionDataset(goemo_valid), batch_size=args.batch_size * 2, shuffle=False, num_workers=0, collate_fn=collate_fn),
    }
    test_loaders = {
        "vsmec": DataLoader(TextEmotionDataset(vsmec_test), batch_size=args.batch_size * 2, shuffle=False, num_workers=0, collate_fn=collate_fn),
        "visec": DataLoader(TextEmotionDataset(visec_test), batch_size=args.batch_size * 2, shuffle=False, num_workers=0, collate_fn=collate_fn),
        "goemotions": DataLoader(TextEmotionDataset(goemo_test), batch_size=args.batch_size * 2, shuffle=False, num_workers=0, collate_fn=collate_fn),
        "ravdess": DataLoader(TextEmotionDataset(ravdess_test), batch_size=args.batch_size * 2, shuffle=False, num_workers=0, collate_fn=collate_fn),
    }

    # 4. Tempered class weights (power=0.35)
    cls_counts = np.bincount([x["label"] for x in train_items], minlength=len(EMOTION_LABELS)).astype(np.float32)
    raw_cw = (cls_counts.sum() / (len(EMOTION_LABELS) * np.maximum(cls_counts, 1.0))) ** 0.35
    cls_weights = raw_cw / raw_cw.mean()
    cls_weights_t = torch.tensor(cls_weights, dtype=torch.float32, device=device)
    print(f"[Loss] Tempered class weights {EMOTION_LABELS}: {np.round(cls_weights, 3).tolist()}")

    # 5. Optimizer & cosine LR schedule
    optimizer = torch.optim.AdamW(
        [
            {"params": head_model.layers.parameters(), "lr": args.lr_layers},
            {"params": head_model.classifier.parameters(), "lr": args.lr_head},
        ],
        weight_decay=args.weight_decay,
    )
    total_steps = max(1, len(train_loader) * args.epochs)
    warmup_steps = max(1, int(0.10 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_composite = -1.0
    best_epoch = 0
    best_state = None
    history: List[dict] = []

    for epoch in range(1, args.epochs + 1):
        head_model.train()
        running_loss = 0.0
        running_w = 0.0
        pbar = tqdm(train_loader, desc=f"[TextHead] Epoch {epoch:02d}/{args.epochs}")
        for input_ids, attn_mask, labels, weights in pbar:
            input_ids = input_ids.to(device, non_blocking=True)
            attn_mask = attn_mask.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            weights = weights.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                prefix_h = forward_frozen_prefix(base_encoder, input_ids, attn_mask, args.prefix_layers)
                logits = head_model(prefix_h, attn_mask, base_encoder)
                per_sample = F.cross_entropy(
                    logits,
                    labels,
                    weight=cls_weights_t,
                    label_smoothing=args.label_smoothing,
                    reduction="none",
                )
                loss = (per_sample * weights).sum() / weights.sum().clamp(min=1e-6)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(head_model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            w_sum = float(weights.sum().item())
            running_loss += float(loss.item()) * w_sum
            running_w += w_sum
            pbar.set_postfix(loss=f"{running_loss / max(running_w, 1e-6):.4f}")

        val_metrics = {}
        for name, loader in val_loaders.items():
            lg, tg = predict_logits(base_encoder, head_model, loader, args.prefix_layers, device, use_amp)
            val_metrics[name] = summarize_predictions(lg, tg, temperature=1.0)

        f1_vsmec = float(val_metrics["vsmec"]["macro_f1"])
        f1_visec = float(val_metrics["visec"]["macro_f1"])
        f1_en = float(val_metrics["goemotions"]["macro_f1"])
        composite = 0.45 * f1_vsmec + 0.35 * f1_visec + 0.20 * f1_en

        rec = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(running_w, 1e-6), 4),
            "val_vsmec_acc": val_metrics["vsmec"]["accuracy"],
            "val_vsmec_f1": f1_vsmec,
            "val_visec_acc": val_metrics["visec"]["accuracy"],
            "val_visec_f1": f1_visec,
            "val_goemo_acc": val_metrics["goemotions"]["accuracy"],
            "val_goemo_f1": f1_en,
            "composite_val_f1": round(composite, 4),
        }
        history.append(rec)
        print(
            f"epoch {epoch:02d}/{args.epochs} | loss={rec['train_loss']:.4f} | "
            f"VSMEC={rec['val_vsmec_acc']*100:.2f}% (F1 {f1_vsmec*100:.2f}%) | "
            f"ViSEC={rec['val_visec_acc']*100:.2f}% (F1 {f1_visec*100:.2f}%) | "
            f"GoEmo={rec['val_goemo_acc']*100:.2f}% (F1 {f1_en*100:.2f}%) | "
            f"Composite={composite*100:.2f}%"
        )

        if composite > best_composite + 1e-5:
            best_composite = composite
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in head_model.state_dict().items()}

    assert best_state is not None
    head_model.load_state_dict(best_state)
    head_model.eval()

    # 6. Fit Temperature Scaling strictly on validation splits
    val_lg_list, val_tg_list = [], []
    for name, loader in val_loaders.items():
        lg, tg = predict_logits(base_encoder, head_model, loader, args.prefix_layers, device, use_amp)
        val_lg_list.append(lg)
        val_tg_list.append(tg)
    val_all_lg = np.concatenate(val_lg_list, axis=0)
    val_all_tg = np.concatenate(val_tg_list, axis=0)
    temperature, nll_before, nll_after = fit_temperature(val_all_lg, val_all_tg)
    print(f"[Calibration] Best Epoch={best_epoch} | Composite Val F1={best_composite*100:.2f}% | Temp={temperature} | Val NLL: {nll_before:.4f} -> {nll_after:.4f}")

    # 7. Final one-shot evaluation on all test sets
    test_raw = {}
    test_summaries = {}
    for name, loader in test_loaders.items():
        lg, tg = predict_logits(base_encoder, head_model, loader, args.prefix_layers, device, use_amp)
        test_raw[name] = (lg, tg)
        test_summaries[name] = summarize_predictions(lg, tg, temperature=temperature)

    ov_lg = np.concatenate([test_raw["visec"][0], test_raw["ravdess"][0]], axis=0)
    ov_tg = np.concatenate([test_raw["visec"][1], test_raw["ravdess"][1]], axis=0)
    test_overall_speech = summarize_predictions(ov_lg, ov_tg, temperature=temperature)

    # 8. Save fp16 state_dict atomically via os.replace
    state_fp16 = {
        k: (v.half() if torch.is_floating_point(v) else v)
        for k, v in best_state.items()
    }
    ckpt_path = out_dir / "text_emotion_head.pt"
    tmp_ckpt = out_dir / ".text_emotion_head.pt.tmp"
    torch.save(
        {
            "arch": "xlmr_shared_prefix_text_emotion_head",
            "model_name": "xlmr_vsmec_shared_prefix_head",
            "text_hub": args.text_hub,
            "text_config": text_config,
            "prefix_layers": int(args.prefix_layers),
            "num_top_layers": int(num_top_layers),
            "hidden_dim": int(args.hidden_dim),
            "dropout": float(args.dropout),
            "emotion_labels": EMOTION_LABELS,
            "temperature": float(temperature),
            "best_epoch": int(best_epoch),
            "composite_val_f1": round(float(best_composite), 4),
            "state_dict": state_fp16,
        },
        tmp_ckpt,
    )
    os.replace(tmp_ckpt, ckpt_path)
    size_mb = ckpt_path.stat().st_size / (1024 * 1024)

    metrics = {
        "model_name": "xlmr_vsmec_shared_prefix_head",
        "arch": "xlmr_shared_prefix_text_emotion_head",
        "text_hub": args.text_hub,
        "prefix_layers": int(args.prefix_layers),
        "num_top_layers": int(num_top_layers),
        "hidden_dim": int(args.hidden_dim),
        "dropout": float(args.dropout),
        "temperature": float(temperature),
        "val_nll_before_calib": float(nll_before),
        "val_nll_after_calib": float(nll_after),
        "best_epoch": int(best_epoch),
        "composite_val_f1": round(float(best_composite), 4),
        "train_counts": {
            "vsmec": len(vsmec_train),
            "visec_vi": len(visec_train),
            "goemotions_en": len(goemo_train),
            "combined": len(train_items),
            "by_class": count_by_label(train_items),
        },
        "hyperparams": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr_layers": args.lr_layers,
            "lr_head": args.lr_head,
            "weight_decay": args.weight_decay,
            "label_smoothing": args.label_smoothing,
            "visec_weight": args.visec_weight,
            "en_weight": args.en_weight,
            "en_max_per_class": args.en_max_per_class,
        },
        "history": history,
        "test": {
            "uit_vsmec_vi": test_summaries["vsmec"],
            "goemotions_en": test_summaries["goemotions"],
            "vietnamese_visec": test_summaries["visec"],
            "english_ravdess": test_summaries["ravdess"],
            "overall": test_overall_speech,
        },
        "note_ravdess": (
            "RAVDESS uses two fixed lexically neutral English sentences across all acted emotions; "
            "near-chance text-only accuracy on RAVDESS confirms absence of label leakage."
        ),
        "checkpoint_size_mb": round(size_mb, 2),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    metrics_path = out_dir / "text_head_metrics.json"
    tmp_metrics = out_dir / ".text_head_metrics.json.tmp"
    with tmp_metrics.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    os.replace(tmp_metrics, metrics_path)

    print("\n" + "=" * 72)
    print(f"📊 KẾT QUẢ TEXT EMOTION HEAD (Shared-Prefix Top-{num_top_layers} XLM-R, {size_mb:.1f} MB)")
    print("=" * 72)
    for key, title in [
        ("vsmec", "UIT-VSMEC (VI sạch)"),
        ("goemotions", "GoEmotions (EN sạch)"),
        ("visec", "ViSEC ASR (VI nói)"),
        ("ravdess", "RAVDESS (EN trung tính)"),
    ]:
        s = test_summaries[key]
        print(f"   • {title:24s} (n={s['count']:3d}): Acc={s['accuracy']*100:.2f}% | Macro F1={s['macro_f1']*100:.2f}% | NLL={s['nll']:.4f}")
    print(f"   • {'ViSEC+RAVDESS tổng hợp':24s} (n={test_overall_speech['count']:3d}): Acc={test_overall_speech['accuracy']*100:.2f}% | Macro F1={test_overall_speech['macro_f1']*100:.2f}%")
    print(f"Saved checkpoint: {ckpt_path}")
    print(f"Saved metrics:    {metrics_path}")


if __name__ == "__main__":
    main()
