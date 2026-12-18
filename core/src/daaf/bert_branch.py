"""Engine B - DistilBERT contextual sentiment classifier.

Covers tokenisation (Stage 3), fine-tuning with validation-based early
stopping (Stage 4) and batched inference (Stages 4-6 and the frontend).
Works on CPU; uses CUDA automatically when available.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from daaf.config import CLASS_NAMES, NUM_CLASSES, get_paths, load_config, set_seed
from daaf.metrics import classification_metrics
from daaf.utils import get_logger, save_json

LOGGER = get_logger("daaf.bert")

PROB_COLUMNS = ["bert_probability_negative", "bert_probability_neutral", "bert_probability_positive"]
BEST_MODEL_DIRNAME = "best_model"
RESUME_FILENAME = "resume_checkpoint.pt"
# Settings that must match for an interrupted run to be resumed.
RESUME_KEYS = ("model_name", "batch_size", "learning_rate", "weight_decay", "warmup_ratio", "max_epochs",
               "random_seed", "group_by_length", "dynamic_batch_trimming", "max_steps_per_epoch",
               "gradient_clip_norm", "early_stopping_patience", "class_weights")


def get_device(prefer: str | None = None) -> torch.device:
    if prefer:
        return torch.device(prefer)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def bert_config() -> dict[str, Any]:
    return load_config("model")["distilbert"]


def load_tokenizer(source: str | Path | None = None):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(source or bert_config()["model_name"]))


def tokenize_texts(tokenizer, texts: Sequence[str], max_length: int | None = None,
                   padding: str | bool = "max_length") -> dict[str, torch.Tensor]:
    cfg = bert_config()
    enc = tokenizer(list(texts), max_length=max_length or cfg["max_length"], padding=padding,
                    truncation=cfg["truncation"], return_tensors="pt")
    return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}


class TokenizedTweetDataset(Dataset):
    """PyTorch dataset over pre-tokenised tensors, keyed by stable sample IDs."""

    def __init__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                 labels: Sequence[int] | torch.Tensor | None, sample_ids: Sequence[str]):
        if len(input_ids) != len(attention_mask) or len(input_ids) != len(sample_ids):
            raise ValueError("input_ids, attention_mask and sample_ids must have the same length")
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.labels = None if labels is None else torch.as_tensor(labels, dtype=torch.long)
        self.sample_ids = list(sample_ids)

    @classmethod
    def from_file(cls, path: Path) -> "TokenizedTweetDataset":
        payload = torch.load(path, weights_only=False)
        return cls(payload["input_ids"], payload["attention_mask"], payload.get("labels"), payload["sample_ids"])

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = {"input_ids": self.input_ids[idx], "attention_mask": self.attention_mask[idx], "index": idx}
        if self.labels is not None:
            item["labels"] = self.labels[idx]
        return item


def trimming_collate(batch: list[dict[str, Any]], trim: bool = True) -> dict[str, torch.Tensor]:
    """Stack a batch and drop padding columns beyond the longest sequence in the batch.

    Removing columns that are padding for *every* row does not change the
    model output (they are masked out), it only saves computation.
    """
    out = {
        "input_ids": torch.stack([b["input_ids"] for b in batch]),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
        "index": torch.tensor([b["index"] for b in batch], dtype=torch.long),
    }
    if "labels" in batch[0]:
        out["labels"] = torch.stack([b["labels"] for b in batch])
    if trim:
        length = int(out["attention_mask"].sum(dim=1).max().item())
        out["input_ids"] = out["input_ids"][:, :length]
        out["attention_mask"] = out["attention_mask"][:, :length]
    return out


class LengthGroupedBatchSampler(torch.utils.data.Sampler):
    """Shuffled batches of similar-length sequences (less padding, same examples per epoch).

    Each epoch: shuffle all indices, cut them into mega-batches of ``mega_batch_factor``
    batches, sort each mega-batch by sequence length, split it into batches and shuffle
    the batch order. Every training example is still seen exactly once per epoch.
    """

    def __init__(self, lengths: Sequence[int], batch_size: int, seed: int = 42, mega_batch_factor: int = 50):
        self.lengths = np.asarray(lengths)
        self.batch_size = batch_size
        self.mega = batch_size * mega_batch_factor
        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        idx = self.rng.permutation(len(self.lengths))
        batches = []
        for start in range(0, len(idx), self.mega):
            chunk = idx[start:start + self.mega]
            chunk = chunk[np.argsort(-self.lengths[chunk], kind="stable")]
            batches += [chunk[i:i + self.batch_size].tolist() for i in range(0, len(chunk), self.batch_size)]
        for j in self.rng.permutation(len(batches)):
            yield batches[j]

    def __len__(self) -> int:
        return math.ceil(len(self.lengths) / self.batch_size)


def make_dataloader(dataset: TokenizedTweetDataset, batch_size: int, shuffle: bool, seed: int = 42,
                    trim: bool = True, group_by_length: bool = False) -> DataLoader:
    collate = lambda b: trimming_collate(b, trim)  # noqa: E731
    if shuffle and group_by_length:
        lengths = dataset.attention_mask.sum(dim=1).tolist()
        return DataLoader(dataset, batch_sampler=LengthGroupedBatchSampler(lengths, batch_size, seed),
                          num_workers=0, collate_fn=collate)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0, generator=generator,
                      collate_fn=collate)


# --------------------------------------------------------------------------- #
# Probability-derived uncertainty measures
# --------------------------------------------------------------------------- #
def entropy(probs: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(probs, float), 1e-12, 1.0)
    return -(p * np.log(p)).sum(axis=1)


def normalized_entropy(probs: np.ndarray) -> np.ndarray:
    return entropy(probs) / math.log(NUM_CLASSES)


def top2_margin(probs: np.ndarray) -> np.ndarray:
    s = np.sort(np.asarray(probs, float), axis=1)
    return s[:, -1] - s[:, -2]


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


# --------------------------------------------------------------------------- #
# Prediction
# --------------------------------------------------------------------------- #
@torch.inference_mode()
def predict_logits(model, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    chunks = []
    for batch in loader:
        out = model(input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device))
        chunks.append(out.logits.float().cpu().numpy())
    return np.concatenate(chunks) if chunks else np.zeros((0, NUM_CLASSES))


def outputs_from_logits(logits: np.ndarray, sample_ids: Sequence[str]) -> pd.DataFrame:
    probs = softmax(logits)
    frame = pd.DataFrame({"sample_id": list(sample_ids)})
    for i, name in enumerate(CLASS_NAMES):
        frame[f"bert_logit_{name.lower()}"] = logits[:, i]
    for i, col in enumerate(PROB_COLUMNS):
        frame[col] = probs[:, i]
    frame["bert_predicted_label"] = probs.argmax(axis=1)
    frame["bert_confidence"] = probs.max(axis=1)
    frame["bert_entropy"] = entropy(probs)
    frame["bert_normalized_entropy"] = normalized_entropy(probs)
    frame["bert_margin"] = top2_margin(probs)
    return frame


class DistilBertPredictor:
    """Loads a fine-tuned checkpoint once and predicts batches of raw texts."""

    def __init__(self, model_dir: Path | None = None, device: str | None = None, batch_size: int | None = None):
        from transformers import AutoModelForSequenceClassification

        cfg = bert_config()
        self.model_dir = Path(model_dir or (get_paths().models_distilbert / BEST_MODEL_DIRNAME))
        if not (self.model_dir / "config.json").is_file():
            raise FileNotFoundError(f"Fine-tuned DistilBERT checkpoint not found in {self.model_dir}. Run Stage 4.")
        self.device = get_device(device)
        self.max_length = cfg["max_length"]
        self.batch_size = batch_size or cfg["eval_batch_size"]
        self.tokenizer = load_tokenizer(self.model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(str(self.model_dir))
        self.model.to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def predict_logits(self, texts: Sequence[str]) -> np.ndarray:
        chunks = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start:start + self.batch_size])
            enc = self.tokenizer(batch, max_length=self.max_length, padding=True, truncation=True,
                                 return_tensors="pt")
            out = self.model(input_ids=enc["input_ids"].to(self.device),
                             attention_mask=enc["attention_mask"].to(self.device))
            chunks.append(out.logits.float().cpu().numpy())
        return np.concatenate(chunks) if chunks else np.zeros((0, NUM_CLASSES))

    def predict(self, texts: Sequence[str], sample_ids: Sequence[str] | None = None) -> pd.DataFrame:
        ids = sample_ids if sample_ids is not None else [f"input_{i}" for i in range(len(texts))]
        return outputs_from_logits(self.predict_logits(texts), ids)


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def class_weights(labels: torch.Tensor, scheme: str) -> torch.Tensor:
    """Per-class loss weights from the training labels.

    ``balanced``: n / (K * count_k), as in scikit-learn. ``sqrt``: the square root of that, a milder
    correction. Both are rescaled so that the average weight per training example is 1.
    """
    counts = torch.bincount(torch.as_tensor(labels), minlength=NUM_CLASSES).double()
    w = counts.sum() / (NUM_CLASSES * counts)
    if scheme == "sqrt":
        w = w.sqrt()
    elif scheme != "balanced":
        raise ValueError(f"unknown class_weights scheme {scheme!r} (use 'balanced' or 'sqrt')")
    w = w / ((w * counts).sum() / counts.sum())
    return w.float()


def _loader_rng_state(loader: DataLoader) -> Any:
    """Shuffle state of the training loader, captured before an epoch starts iterating."""
    sampler = loader.batch_sampler
    if isinstance(sampler, LengthGroupedBatchSampler):
        return {"kind": "numpy", "state": sampler.rng.bit_generator.state}
    return {"kind": "torch", "state": loader.generator.get_state()}


def _set_loader_rng_state(loader: DataLoader, saved: Any) -> None:
    if saved["kind"] == "numpy":
        loader.batch_sampler.rng.bit_generator.state = saved["state"]
    else:
        loader.generator.set_state(saved["state"])


def _atomic_torch_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


@dataclass
class TrainingResult:
    best_epoch: int
    best_validation_macro_f1: float
    history: list[dict[str, Any]] = field(default_factory=list)
    model_dir: str = ""
    reused_existing: bool = False
    total_seconds: float = 0.0


def train_distilbert(train_ds: TokenizedTweetDataset, val_ds: TokenizedTweetDataset,
                     output_dir: Path | None = None, overrides: dict[str, Any] | None = None,
                     progress: Callable[[str], None] | None = None) -> TrainingResult:
    """Fine-tune DistilBERT (train split only) with early stopping on validation macro F1.

    The best checkpoint (by validation macro F1) is written to
    ``<output_dir>/best_model``. If it already exists and
    ``reuse_existing_checkpoint`` is true, training is skipped and the stored
    history is returned.

    Every ``checkpoint_every_steps`` optimizer steps (and at the end of every
    epoch) the full training state is written to ``<output_dir>/resume_checkpoint.pt``.
    If that file exists when training starts, the interrupted run continues from
    the last saved step with the same data order. It is deleted once training ends.
    """
    from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup

    cfg = {**bert_config(), **(overrides or {})}
    output_dir = Path(output_dir or get_paths().models_distilbert)
    best_dir = output_dir / BEST_MODEL_DIRNAME
    history_path = output_dir / "training_history.json"
    resume_path = output_dir / RESUME_FILENAME
    checkpoint_every = int(cfg.get("checkpoint_every_steps") or 0)
    log = progress or LOGGER.info

    if cfg.get("reuse_existing_checkpoint") and (best_dir / "config.json").is_file() and history_path.is_file():
        import json

        stored = json.loads(history_path.read_text(encoding="utf-8"))
        log(f"Reusing existing fine-tuned checkpoint at {best_dir.name}/ (set reuse_existing_checkpoint=false to retrain)")
        return TrainingResult(stored["best_epoch"], stored["best_validation_macro_f1"], stored["history"],
                              str(best_dir), True, stored.get("total_seconds", 0.0))

    set_seed(cfg["random_seed"])
    if cfg.get("cpu_threads"):
        torch.set_num_threads(int(cfg["cpu_threads"]))
    device = get_device()
    log(f"Training on {device} with {torch.get_num_threads()} CPU threads")

    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["model_name"], num_labels=NUM_CLASSES,
        id2label={i: c for i, c in enumerate(CLASS_NAMES)}, label2id={c: i for i, c in enumerate(CLASS_NAMES)})
    model.to(device)

    trim = bool(cfg.get("dynamic_batch_trimming", True))
    train_loader = make_dataloader(train_ds, cfg["batch_size"], shuffle=True, seed=cfg["random_seed"], trim=trim,
                                   group_by_length=bool(cfg.get("group_by_length", False)))
    val_loader = make_dataloader(val_ds, cfg["eval_batch_size"], shuffle=False, trim=trim)
    max_steps_per_epoch = cfg.get("max_steps_per_epoch")
    steps_per_epoch = len(train_loader) if not max_steps_per_epoch else min(len(train_loader), max_steps_per_epoch)
    total_steps = steps_per_epoch * cfg["max_epochs"]

    no_decay = ("bias", "LayerNorm.weight")
    groups = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
         "weight_decay": cfg["weight_decay"]},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(groups, lr=cfg["learning_rate"])
    scheduler = get_linear_schedule_with_warmup(optimizer, int(cfg.get("warmup_ratio", 0.0) * total_steps), total_steps)
    loss_fn = torch.nn.CrossEntropyLoss()  # unweighted: used for the reported validation loss
    train_loss_fn = loss_fn
    if cfg.get("class_weights"):
        weights = class_weights(train_ds.labels, cfg["class_weights"])
        train_loss_fn = torch.nn.CrossEntropyLoss(weight=weights.to(device))
        log(f"Class-weighted training loss ({cfg['class_weights']}): "
            + ", ".join(f"{c}={w:.3f}" for c, w in zip(CLASS_NAMES, weights.tolist())))

    history: list[dict[str, Any]] = []
    best_f1, best_epoch, patience_left = -1.0, 0, cfg["early_stopping_patience"]
    start_all = time.perf_counter()
    val_labels = val_ds.labels.numpy()

    # ---- resume an interrupted run ------------------------------------------------
    start_epoch, resume_step, resume_running, resume_seen, resume_train_secs = 1, 0, 0.0, 0, 0.0
    prior_seconds, epoch_rng, resume_torch_rng = 0.0, None, None
    if resume_path.is_file():
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        mismatched = [k for k in RESUME_KEYS if state["config"].get(k) != cfg.get(k)]
        if mismatched:
            raise RuntimeError(f"{resume_path} was written with different settings ({', '.join(mismatched)}). "
                               "Restore those settings or delete the file to start over.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        resume_torch_rng = state["torch_rng"]
        history, best_f1, best_epoch, patience_left = (state["history"], state["best_f1"], state["best_epoch"],
                                                       state["patience_left"])
        start_epoch, resume_step = state["epoch"], state["step"]
        resume_running, resume_seen, resume_train_secs = state["running"], state["seen"], state["epoch_train_seconds"]
        prior_seconds, epoch_rng = state["total_seconds"], state["epoch_loader_rng"]
        log(f"Resuming from {resume_path.name}: epoch {start_epoch}, after step {resume_step}/{steps_per_epoch}")

    def save_resume(epoch: int, step: int, running: float, seen: int, epoch_secs: float, loader_rng: Any) -> None:
        _atomic_torch_save({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "torch_rng": torch.get_rng_state(), "epoch_loader_rng": loader_rng,
            "epoch": epoch, "step": step, "running": running, "seen": seen, "epoch_train_seconds": epoch_secs,
            "history": history, "best_f1": best_f1, "best_epoch": best_epoch, "patience_left": patience_left,
            "total_seconds": prior_seconds + time.perf_counter() - start_all, "config": cfg,
        }, resume_path)

    for epoch in range(start_epoch, cfg["max_epochs"] + 1):
        model.train()
        if epoch == start_epoch and epoch_rng is not None:
            _set_loader_rng_state(train_loader, epoch_rng)  # replay the interrupted epoch's batch order
            skip, running, seen, carried_secs = resume_step, resume_running, resume_seen, resume_train_secs
        else:
            skip, running, seen, carried_secs = 0, 0.0, 0, 0.0
        epoch_rng = _loader_rng_state(train_loader)
        # Creating the iterator draws a base seed from the global torch RNG. The saved RNG state was taken
        # before that draw for an end-of-epoch save and after it for a mid-epoch save, so restore it on the
        # matching side and dropout continues exactly as in an uninterrupted run.
        if resume_torch_rng is not None and skip == 0:
            torch.set_rng_state(resume_torch_rng)
            resume_torch_rng = None
        batches = iter(train_loader)
        if resume_torch_rng is not None:
            torch.set_rng_state(resume_torch_rng)
            resume_torch_rng = None
        t0 = time.perf_counter()
        for step, batch in enumerate(batches, start=1):
            if max_steps_per_epoch and step > max_steps_per_epoch:
                break
            if step <= skip:
                continue
            optimizer.zero_grad(set_to_none=True)
            logits = model(input_ids=batch["input_ids"].to(device),
                           attention_mask=batch["attention_mask"].to(device)).logits
            loss = train_loss_fn(logits, batch["labels"].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip_norm"])
            optimizer.step()
            scheduler.step()
            running += loss.item() * len(batch["labels"])
            seen += len(batch["labels"])
            if step % 100 == 0:
                rate = (time.perf_counter() - t0) / (step - skip)
                log(f"epoch {epoch} step {step}/{steps_per_epoch} loss={running / seen:.4f} "
                    f"({rate:.2f}s/step, ~{rate * (steps_per_epoch - step) / 60:.1f} min left in epoch)")
            if checkpoint_every and step % checkpoint_every == 0 and step < steps_per_epoch:
                save_resume(epoch, step, running, seen, carried_secs + time.perf_counter() - t0, epoch_rng)
                log(f"  resume checkpoint saved (epoch {epoch} step {step})")
        train_seconds = carried_secs + time.perf_counter() - t0

        val_logits = predict_logits(model, val_loader, device)
        val_probs = softmax(val_logits)
        val_loss = float(loss_fn(torch.tensor(val_logits), torch.tensor(val_labels)).item())
        m = classification_metrics(val_labels, val_probs.argmax(axis=1))
        record = {"epoch": epoch, "train_loss": running / max(seen, 1), "validation_loss": val_loss,
                  "validation_accuracy": m["accuracy"], "validation_macro_f1": m["macro_f1"],
                  "validation_weighted_f1": m["weighted_f1"], "train_seconds": train_seconds,
                  "learning_rate_end": scheduler.get_last_lr()[0]}
        history.append(record)
        log(f"epoch {epoch}: train_loss={record['train_loss']:.4f} val_loss={val_loss:.4f} "
            f"val_acc={m['accuracy']:.4f} val_macroF1={m['macro_f1']:.4f} ({train_seconds / 60:.1f} min)")

        if m["macro_f1"] > best_f1:
            best_f1, best_epoch, patience_left = m["macro_f1"], epoch, cfg["early_stopping_patience"]
            best_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(best_dir))
            log(f"  new best checkpoint saved (epoch {epoch})")
        else:
            patience_left -= 1
            if patience_left <= 0:
                log(f"Early stopping: no validation macro-F1 improvement for "
                    f"{cfg['early_stopping_patience']} epoch(s)")
                break
        if checkpoint_every and epoch < cfg["max_epochs"]:
            # Epoch finished and validated: a restart continues at the start of the next epoch.
            save_resume(epoch + 1, 0, 0.0, 0, 0.0, _loader_rng_state(train_loader))

    total = prior_seconds + time.perf_counter() - start_all
    save_json({"best_epoch": best_epoch, "best_validation_macro_f1": best_f1, "history": history,
               "total_seconds": total, "device": str(device), "config": cfg}, history_path)
    resume_path.unlink(missing_ok=True)
    return TrainingResult(best_epoch, best_f1, history, str(best_dir), False, total)
