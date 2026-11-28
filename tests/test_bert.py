"""Tests for the BERT fine-tuning pipeline (src/bert_train.py, src/bert_model.py).

Run in the BERT environment (requirements-bert.txt); skipped where torch or
transformers is not installed (e.g. the demo environment). They need no network: a
tiny randomly initialised BERT and a toy vocabulary are built locally, and training
runs on synthetic splits written to a temporary directory.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.bert_train import (  # noqa: E402
    CLASSES,
    PROCESSED_DIR,
    SPLIT_FINGERPRINTS,
    load_split,
    split_fingerprint,
    stratified_limit,
)

WORDS = {
    "Anxiety": ["worry", "panic", "nervous", "restless"],
    "Depression": ["empty", "tired", "hopeless", "numb"],
    "Normal": ["lunch", "friends", "movie", "sunny"],
    "Suicidal": ["die", "end", "goodbye", "pain"],
}


def _toy_split(n_per_class: int, seed: int) -> pd.DataFrame:
    import random

    rng = random.Random(seed)
    rows = []
    for label, words in WORDS.items():
        for _ in range(n_per_class):
            text = " ".join(rng.choice(words) for _ in range(6))
            rows.append({"Unique_ID": "", "text": text, "status": label, "clean_text": text})
    return pd.DataFrame(rows).sample(frac=1.0, random_state=seed)


# ---------------------------------------------------------------------------
# Data helpers (no torch needed)
# ---------------------------------------------------------------------------
def test_fingerprint_ignores_line_endings_but_not_content(tmp_path):
    df = _toy_split(3, 0)
    unix, windows = tmp_path / "u.csv", tmp_path / "w.csv"
    df.to_csv(unix, index=False, lineterminator="\n")
    df.to_csv(windows, index=False, lineterminator="\r\n")
    read = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False)  # noqa: E731
    assert split_fingerprint(read(unix)) == split_fingerprint(read(windows))
    changed = read(unix)
    changed.loc[0, "clean_text"] += "!"
    assert split_fingerprint(changed) != split_fingerprint(read(unix))


@pytest.mark.parametrize("name", ["train", "val", "test"])
def test_real_splits_match_recorded_fingerprints(name):
    if not (PROCESSED_DIR / f"{name}.csv").exists():
        pytest.skip("Processed splits not present")
    df = load_split(name)  # raises if the fingerprint differs
    assert split_fingerprint(df) == SPLIT_FINGERPRINTS[name]


def test_load_split_rejects_mismatch_and_bad_labels(tmp_path):
    _toy_split(2, 0).to_csv(tmp_path / "train.csv", index=False)
    with pytest.raises(ValueError, match="fingerprint"):
        load_split("train", tmp_path)
    assert len(load_split("train", tmp_path, check=False)) == 8
    bad = _toy_split(2, 0).assign(status="Stress")
    bad.to_csv(tmp_path / "val.csv", index=False)
    with pytest.raises(ValueError, match="Unexpected labels"):
        load_split("val", tmp_path, check=False)
    with pytest.raises(FileNotFoundError, match="preprocess"):
        load_split("test", tmp_path)


def test_stratified_limit_keeps_all_classes():
    df = _toy_split(50, 1)
    small = stratified_limit(df, 40, seed=42)
    assert len(small) == 40
    assert small["status"].value_counts().to_dict() == {c: 10 for c in CLASSES}


# ---------------------------------------------------------------------------
# End-to-end with a tiny local model
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def tiny_model_dir(tmp_path_factory):
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    d = tmp_path_factory.mktemp("tiny_bert")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + sorted({w for ws in WORDS.values() for w in ws})
    (d / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    tok = transformers.BertTokenizerFast(vocab_file=str(d / "vocab.txt"), do_lower_case=True)
    tok.save_pretrained(d)
    cfg = transformers.BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2,
                                  num_attention_heads=2, intermediate_size=64, max_position_embeddings=64)
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)  # fixed initial weights, so the learning test is deterministic
    transformers.BertForSequenceClassification(cfg).save_pretrained(d)
    return d


@pytest.fixture(scope="module")
def trained(tiny_model_dir, tmp_path_factory):
    from src.bert_train import DEFAULTS, train

    data = tmp_path_factory.mktemp("splits")
    for name, seed in (("train", 1), ("val", 2), ("test", 3)):
        _toy_split(30 if name == "train" else 10, seed).to_csv(data / f"{name}.csv", index=False)
    out = tmp_path_factory.mktemp("out")
    cfg = {**DEFAULTS, "model_name": str(tiny_model_dir), "epochs": 3, "batch_size": 4, "warmup_ratio": 0.0,
           "max_length": 32, "learning_rate": 1e-3, "run_name": "tiny"}
    result = train(cfg, processed_dir=data, output_dir=out / "ckpt", evidence_path=out / "result.json",
                   eval_test=True, check_splits=False, device_name="cpu")
    return result, out, data


def test_training_writes_checkpoint_logits_and_evidence(trained):
    result, out, _ = trained
    assert (out / "ckpt" / "config.json").exists()
    assert (out / "ckpt" / "val_logits.npy").exists() and (out / "ckpt" / "test_logits.npy").exists()
    saved = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert saved["selected_epoch"] in (1, 2, 3)
    assert len(saved["history"]) == 3
    best = max(h["val_macro_f1"] for h in saved["history"])
    assert saved["validation_metrics"]["macro_f1"] == pytest.approx(best)
    assert saved["test_metrics"]["confusion_matrix_labels"] == CLASSES
    assert sum(map(sum, saved["test_metrics"]["confusion_matrix"])) == 40
    assert (out / "test_confusion_matrix_bert_tiny.png").exists()


def test_tiny_model_learns_the_toy_task(trained):
    # A 2-layer, 32-unit model only checks that training works: loss falls and the
    # model clearly beats chance (0.25 on four balanced classes). Seeded, so stable.
    result, _, _ = trained
    history = result["history"]
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    assert result["validation_metrics"]["accuracy"] >= 0.5


def test_inference_wrapper_matches_saved_logits(trained):
    import numpy as np

    from src.bert_model import BertTextClassifier

    result, out, _ = trained
    clf = BertTextClassifier(out / "ckpt", device="cpu", max_length=32)
    assert list(clf.classes_) == CLASSES
    texts = ["worry panic nervous", "lunch friends movie"]
    logits = clf.decision_function(texts)
    assert logits.shape == (2, 4)
    probs = clf.predict_proba(texts)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert list(clf.predict(texts)) == [CLASSES[i] for i in logits.argmax(axis=1)]


def test_evaluate_checkpoint_reproduces_training_logits(trained, tmp_path):
    import numpy as np

    from src.bert_train import DEFAULTS, evaluate_checkpoint

    result, out, data = trained
    saved_test = np.load(out / "ckpt" / "test_logits.npy")
    cfg = {**DEFAULTS, "model_name": "tiny", "max_length": 32, "run_name": "tiny-eval"}
    r = evaluate_checkpoint(out / "ckpt", cfg, processed_dir=data, evidence_path=tmp_path / "eval.json",
                            note="test", check_splits=False, device_name="cpu")
    assert np.allclose(np.load(out / "ckpt" / "test_logits.npy"), saved_test, atol=1e-5)
    assert r["mode"] == "evaluate_checkpoint" and r["history"] is None
    assert r["test_metrics"]["confusion_matrix"] == result["test_metrics"]["confusion_matrix"]
    assert (tmp_path / "eval.json").exists() and (tmp_path / "test_confusion_matrix_bert_tiny-eval.png").exists()
