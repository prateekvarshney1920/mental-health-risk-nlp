"""Phase 3: fine-tune a BERT-family model on the same splits as the baselines.

Protocol
--------
- Same data as every other run: data/processed/{train,val,test}.csv, column
  `clean_text`, labels Anxiety / Depression / Normal / Suicidal. The script refuses to
  run if the splits' content fingerprints differ from the ones recorded here, so a run
  on Colab is guaranteed to use the exact rows used locally.
- Fine-tune on train only. After every epoch, score the validation split; keep the
  checkpoint with the best validation macro-F1 (the same criterion as Phase 2).
- With --eval-test, score the held-out test split ONCE with the selected checkpoint.
  Unlike the TF-IDF baseline, the model is not retrained on train+val afterwards
  (one more fine-tuning run would double the GPU cost); this difference is recorded.
- Validation and test logits are saved, so the risk layer can later be recalibrated
  for this model without re-running inference.

The labels are dataset categories, not diagnoses or risk levels.

Hardware
--------
Use a GPU (Google Colab T4 or better): see notebooks/bert_finetune_colab.ipynb. On a
CPU or Apple-silicon laptop, use --limit for a smoke test only.

Usage
-----
    python src/bert_train.py --eval-test                          # full run (GPU)
    python src/bert_train.py --model-name distilbert-base-uncased --eval-test
    python src/bert_train.py --limit 200 --epochs 1 --model-name prajjwal1/bert-tiny   # smoke test
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.baseline import compute_metrics, save_confusion_matrix_plot  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
MODELS_DIR = REPO_ROOT / "models" / "bert"  # gitignored: checkpoints are ~400 MB
EVIDENCE_DIR = REPO_ROOT / "evidence" / "experiments"
SCRATCH_DIR = REPO_ROOT / "evidence" / "scratch"  # gitignored: smoke-test output
BASELINE_RESULTS = EVIDENCE_DIR / "baseline_results.json"

CLASSES = ["Anxiety", "Depression", "Normal", "Suicidal"]
TEXT_COL, LABEL_COL = "clean_text", "status"

# SHA-256 over "status\tclean_text\n" for every row, in file order. Content-based, so
# Windows (CRLF) and Unix line endings give the same value. Recorded from the splits
# used by EXP-001 to EXP-120 and reproduced by `python src/preprocess.py`.
SPLIT_FINGERPRINTS = {
    "train": "b3a79e9231e351414b9280dbabc8d6e0d4a748c823280bccbb44548e25ee68ac",
    "val": "0420e1d9d61cd908ae7f7b525eec84fc11a1f709ce73cf79feaea4ae4c26b70b",
    "test": "0e83ff091c96d8fc4be7931685c8723dfa8037021545599697cb0378ca463470",
}

DEFAULTS: dict[str, Any] = {
    "model_name": "bert-base-uncased",
    "max_length": 256,
    "epochs": 3,
    "batch_size": 16,
    "eval_batch_size": 64,
    "learning_rate": 2e-5,
    "weight_decay": 0.01,
    "warmup_ratio": 0.1,
    "max_grad_norm": 1.0,
    "seed": 42,
}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def split_fingerprint(df: pd.DataFrame) -> str:
    h = hashlib.sha256()
    for s, t in zip(df[LABEL_COL], df[TEXT_COL]):
        h.update(s.encode("utf-8"))
        h.update(b"\t")
        h.update(t.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def load_split(name: str, processed_dir: Path = PROCESSED_DIR, check: bool = True) -> pd.DataFrame:
    path = processed_dir / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Create the splits with `python src/download_dataset.py "
            "--accept-license` then `python src/preprocess.py`."
        )
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    bad = set(df[LABEL_COL]) - set(CLASSES)
    if bad:
        raise ValueError(f"Unexpected labels in {path}: {bad}")
    if check and split_fingerprint(df) != SPLIT_FINGERPRINTS[name]:
        raise ValueError(
            f"{path} does not match the recorded split fingerprint, so results would not be "
            "comparable with the baselines. Regenerate it with src/preprocess.py (seed 42)."
        )
    return df


def stratified_limit(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """About n rows with the split's class proportions (smoke tests only)."""
    frac = min(1.0, n / len(df))
    parts = [g.sample(frac=frac, random_state=seed) for _, g in df.groupby(LABEL_COL, sort=True)]
    return pd.concat(parts).sample(frac=1.0, random_state=seed)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def pick_device(requested: str | None = None):
    import torch

    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class _Encoded:
    """Pre-tokenised split; padding happens per batch."""

    def __init__(self, tokenizer, texts: list[str], labels: list[int] | None, max_length: int):
        enc = tokenizer(texts, truncation=True, max_length=max_length)
        self.input_ids = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]
        self.labels = labels

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, i: int) -> dict[str, Any]:
        item = {"input_ids": self.input_ids[i], "attention_mask": self.attention_mask[i]}
        if self.labels is not None:
            item["labels"] = self.labels[i]
        return item


def truncation_rate(tokenizer, texts: list[str], max_length: int) -> float:
    lengths = [len(ids) for ids in tokenizer(texts, truncation=False)["input_ids"]]
    return float(np.mean([n > max_length for n in lengths]))


def predict_logits(model, tokenizer, texts: list[str], max_length: int, batch_size: int, device) -> np.ndarray:
    import torch
    from torch.utils.data import DataLoader
    from transformers import DataCollatorWithPadding

    ds = _Encoded(tokenizer, texts, None, max_length)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        collate_fn=DataCollatorWithPadding(tokenizer))
    model.eval()
    out = []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with _autocast(device):
                out.append(model(**batch).logits.float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, len(CLASSES)))


def _autocast(device):
    import contextlib

    import torch

    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.autocast("cuda", dtype=dtype)
    return contextlib.nullcontext()


def train(
    cfg: dict[str, Any],
    processed_dir: Path = PROCESSED_DIR,
    output_dir: Path | None = None,
    evidence_path: Path | None = None,
    limit: int | None = None,
    eval_test: bool = False,
    check_splits: bool = True,
    device_name: str | None = None,
) -> dict[str, Any]:
    import torch
    import transformers
    from torch.utils.data import DataLoader
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        get_linear_schedule_with_warmup,
    )

    t_start = time.perf_counter()
    set_seed(cfg["seed"])
    device = pick_device(device_name)
    run_name = cfg.get("run_name") or cfg["model_name"].split("/")[-1]
    smoke = limit is not None
    output_dir = output_dir or MODELS_DIR / run_name
    evidence_path = evidence_path or (SCRATCH_DIR if smoke else EVIDENCE_DIR) / f"bert_{run_name}_results.json"
    output_dir.mkdir(parents=True, exist_ok=True)
    evidence_path.parent.mkdir(parents=True, exist_ok=True)

    splits = {n: load_split(n, processed_dir, check=check_splits) for n in ("train", "val")}
    if eval_test:
        splits["test"] = load_split("test", processed_dir, check=check_splits)
    if smoke:
        splits = {n: stratified_limit(df, limit, cfg["seed"]) for n, df in splits.items()}
    label_id = {c: i for i, c in enumerate(CLASSES)}
    print(f"Device {device} · model {cfg['model_name']} · "
          + " · ".join(f"{n} {len(df)}" for n, df in splits.items()))

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["model_name"], num_labels=len(CLASSES),
        id2label=dict(enumerate(CLASSES)), label2id=label_id,
        ignore_mismatched_sizes=True,  # a starting checkpoint's own head (if any) is replaced
    ).to(device)

    train_df = splits["train"]
    train_texts = train_df[TEXT_COL].tolist()
    trunc = truncation_rate(tokenizer, train_texts, cfg["max_length"])
    print(f"Training texts longer than {cfg['max_length']} tokens (truncated): {trunc:.1%}")
    train_ds = _Encoded(tokenizer, train_texts, [label_id[s] for s in train_df[LABEL_COL]], cfg["max_length"])
    gen = torch.Generator().manual_seed(cfg["seed"])
    loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, generator=gen,
                        collate_fn=DataCollatorWithPadding(tokenizer))

    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    params = [
        {"params": [p for n, p in model.named_parameters() if not n.endswith(no_decay)],
         "weight_decay": cfg["weight_decay"]},
        {"params": [p for n, p in model.named_parameters() if n.endswith(no_decay)], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(params, lr=cfg["learning_rate"])
    total_steps = len(loader) * cfg["epochs"]
    scheduler = get_linear_schedule_with_warmup(optimizer, int(cfg["warmup_ratio"] * total_steps), total_steps)
    use_scaler = device.type == "cuda" and not torch.cuda.is_bf16_supported()
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None

    val_texts = splits["val"][TEXT_COL].tolist()
    val_labels = splits["val"][LABEL_COL].tolist()
    history: list[dict[str, Any]] = []
    best_f1, best_epoch, best_val_logits = -1.0, None, None
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        t0, running, steps = time.perf_counter(), 0.0, 0
        for step, batch in enumerate(loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            with _autocast(device):
                loss = model(**batch).loss
            if scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
            else:
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"])
            if scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            running += float(loss.detach())
            steps += 1
            if step % 200 == 0:
                print(f"  epoch {epoch} step {step}/{len(loader)} loss {running / steps:.4f}")
        val_logits = predict_logits(model, tokenizer, val_texts, cfg["max_length"], cfg["eval_batch_size"], device)
        val_pred = [CLASSES[i] for i in val_logits.argmax(axis=1)]
        m = compute_metrics(val_labels, val_pred, CLASSES)
        history.append({"epoch": epoch, "train_loss": running / max(steps, 1),
                        "val_macro_f1": m["macro_f1"], "val_accuracy": m["accuracy"],
                        "seconds": round(time.perf_counter() - t0, 1)})
        print(f"Epoch {epoch}: train loss {running / max(steps, 1):.4f} · val macro-F1 "
              f"{m['macro_f1']:.4f} · accuracy {m['accuracy']:.4f}")
        if m["macro_f1"] > best_f1:
            best_f1, best_epoch, best_val_logits, best_val_metrics = m["macro_f1"], epoch, val_logits, m
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)

    np.save(output_dir / "val_logits.npy", best_val_logits)
    result: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_id": cfg.get("experiment_id", "EXP-040" if not smoke else "smoke-test"),
        "smoke_test": smoke,
        "config": cfg,
        "procedure": (
            "Fine-tuned on train only; checkpoint selected by validation macro-F1 after each "
            "epoch; test scored once with the selected checkpoint (not retrained on train+val, "
            "unlike the TF-IDF baseline)."
        ),
        "split_sizes": {n: len(df) for n, df in splits.items()},
        "split_fingerprints_checked": check_splits,
        "train_truncation_rate": trunc,
        "history": history,
        "selected_epoch": best_epoch,
        "validation_metrics": best_val_metrics,
        "test_metrics": None,
        "checkpoint_dir": str(output_dir.relative_to(REPO_ROOT)) if output_dir.is_relative_to(REPO_ROOT) else str(output_dir),
        "environment": {
            "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        },
    }
    if BASELINE_RESULTS.exists():
        b = json.loads(BASELINE_RESULTS.read_text(encoding="utf-8"))
        result["baseline_reference"] = {
            "model": "TF-IDF + LinearSVC (EXP-020/021)",
            "val_macro_f1": b["model_selection"]["selected_val_macro_f1"],
            "test_macro_f1": b["test_evaluation"]["metrics"]["macro_f1"],
            "test_accuracy": b["test_evaluation"]["metrics"]["accuracy"],
        }

    if eval_test:
        model = AutoModelForSequenceClassification.from_pretrained(output_dir).to(device)
        test_texts = splits["test"][TEXT_COL].tolist()
        test_logits = predict_logits(model, tokenizer, test_texts, cfg["max_length"], cfg["eval_batch_size"], device)
        np.save(output_dir / "test_logits.npy", test_logits)
        test_pred = [CLASSES[i] for i in test_logits.argmax(axis=1)]
        result["test_metrics"] = compute_metrics(splits["test"][LABEL_COL].tolist(), test_pred, CLASSES)
        cm_path = evidence_path.with_name(f"test_confusion_matrix_bert_{run_name}.png")
        save_confusion_matrix_plot(result["test_metrics"]["confusion_matrix"], CLASSES,
                                   f"Test — {cfg['model_name']}", cm_path)
        print(f"TEST macro-F1 {result['test_metrics']['macro_f1']:.4f} · accuracy "
              f"{result['test_metrics']['accuracy']:.4f}")

    result["seconds_total"] = round(time.perf_counter() - t_start, 1)
    with open(evidence_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2)
    print(f"Selected epoch {best_epoch} (val macro-F1 {best_f1:.4f}). Wrote {evidence_path}")
    return result


def evaluate_checkpoint(
    checkpoint_dir: Path,
    cfg: dict[str, Any],
    processed_dir: Path = PROCESSED_DIR,
    evidence_path: Path | None = None,
    note: str = "",
    check_splits: bool = True,
    device_name: str | None = None,
) -> dict[str, Any]:
    """Score an existing checkpoint on validation and, once, on test; no training.

    For a run whose training was interrupted: the checkpoint on disk is the best epoch
    by validation macro-F1 among the epochs that completed. Records that honestly via
    `note`; per-epoch history is not available in this mode.
    """
    import torch
    import transformers
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    t_start = time.perf_counter()
    set_seed(cfg["seed"])
    device = pick_device(device_name)
    checkpoint_dir = Path(checkpoint_dir)
    run_name = cfg.get("run_name") or cfg["model_name"].split("/")[-1]
    evidence_path = evidence_path or EVIDENCE_DIR / f"bert_{run_name}_results.json"
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    splits = {n: load_split(n, processed_dir, check=check_splits) for n in ("train", "val", "test")}
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint_dir).to(device)
    labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
    if labels != CLASSES:
        raise ValueError(f"Checkpoint label order {labels} differs from {CLASSES}.")
    print(f"Device {device} · evaluating {checkpoint_dir}")
    trunc = truncation_rate(tokenizer, splits["train"][TEXT_COL].tolist(), cfg["max_length"])
    out: dict[str, Any] = {}
    for name in ("val", "test"):
        logits = predict_logits(model, tokenizer, splits[name][TEXT_COL].tolist(), cfg["max_length"],
                                cfg["eval_batch_size"], device)
        np.save(checkpoint_dir / f"{name}_logits.npy", logits)
        out[name] = compute_metrics(splits[name][LABEL_COL].tolist(), [CLASSES[i] for i in logits.argmax(axis=1)], CLASSES)
        print(f"{name.upper()} macro-F1 {out[name]['macro_f1']:.4f} · accuracy {out[name]['accuracy']:.4f}")
    cm_path = evidence_path.with_name(f"test_confusion_matrix_bert_{run_name}.png")
    save_confusion_matrix_plot(out["test"]["confusion_matrix"], CLASSES, f"Test — {cfg['model_name']}", cm_path)
    result: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_id": cfg.get("experiment_id", "EXP-040"),
        "smoke_test": False,
        "mode": "evaluate_checkpoint",
        "config": cfg,
        "procedure": (
            "Evaluate-only: an existing checkpoint (best validation macro-F1 among the epochs that "
            "completed) was scored on the validation split and once on the test split. No training "
            "in this step."
        ),
        "run_note": note,
        "split_sizes": {n: len(df) for n, df in splits.items()},
        "split_fingerprints_checked": check_splits,
        "train_truncation_rate": trunc,
        "history": None,
        "selected_epoch": None,
        "validation_metrics": out["val"],
        "test_metrics": out["test"],
        "checkpoint_dir": str(checkpoint_dir),
        "environment": {
            "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "torch": torch.__version__, "transformers": transformers.__version__,
            "python": sys.version.split()[0], "platform": platform.platform(),
        },
    }
    if BASELINE_RESULTS.exists():
        b = json.loads(BASELINE_RESULTS.read_text(encoding="utf-8"))
        result["baseline_reference"] = {
            "model": "TF-IDF + LinearSVC (EXP-020/021)",
            "val_macro_f1": b["model_selection"]["selected_val_macro_f1"],
            "test_macro_f1": b["test_evaluation"]["metrics"]["macro_f1"],
            "test_accuracy": b["test_evaluation"]["metrics"]["accuracy"],
        }
    result["seconds_total"] = round(time.perf_counter() - t_start, 1)
    with open(evidence_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2)
    print(f"Wrote {evidence_path}")
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model-name", default=DEFAULTS["model_name"])
    p.add_argument("--run-name", default=None, help="Defaults to the model name.")
    p.add_argument("--experiment-id", default=None, help="e.g. EXP-040 (default for full runs).")
    for key in ("max_length", "epochs", "batch_size", "eval_batch_size", "seed"):
        p.add_argument(f"--{key.replace('_', '-')}", type=int, default=DEFAULTS[key])
    for key in ("learning_rate", "weight_decay", "warmup_ratio", "max_grad_norm"):
        p.add_argument(f"--{key.replace('_', '-')}", type=float, default=DEFAULTS[key])
    p.add_argument("--limit", type=int, default=None,
                   help="Smoke test: about this many rows per split (output goes to evidence/scratch/).")
    p.add_argument("--eval-test", action="store_true", help="Score the test split once with the selected checkpoint.")
    p.add_argument("--device", default=None, help="cuda, mps or cpu (default: best available).")
    p.add_argument("--output-dir", type=Path, default=None,
                   help="Checkpoint and logits folder (default models/bert/<run>). On Colab, point it at Google Drive.")
    p.add_argument("--evidence-path", type=Path, default=None,
                   help="Results JSON path (default evidence/experiments/bert_<run>_results.json).")
    p.add_argument("--evaluate-checkpoint", type=Path, default=None,
                   help="Skip training: score this saved checkpoint on validation and once on test.")
    p.add_argument("--run-note", default="", help="Free-text note recorded with an evaluate-only run.")
    a = p.parse_args()
    cfg = {k: getattr(a, k) for k in DEFAULTS}
    cfg["run_name"] = a.run_name
    if a.experiment_id:
        cfg["experiment_id"] = a.experiment_id
    if a.evaluate_checkpoint:
        evaluate_checkpoint(a.evaluate_checkpoint, cfg, evidence_path=a.evidence_path, note=a.run_note,
                            device_name=a.device)
        return
    train(cfg, output_dir=a.output_dir, evidence_path=a.evidence_path, limit=a.limit,
          eval_test=a.eval_test, device_name=a.device)


if __name__ == "__main__":
    main()
