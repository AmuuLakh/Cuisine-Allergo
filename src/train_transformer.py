import argparse
import csv
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Sequence


def compute_positive_weights(labels: Sequence[Sequence[int]]) -> list[float]:
    """Return negative-to-positive ratios for each label."""
    if not labels:
        raise ValueError("Training labels must not be empty.")
    width = len(labels[0])
    if width == 0 or any(len(row) != width for row in labels):
        raise ValueError("Training labels must have a consistent, non-empty width.")

    row_count = len(labels)
    weights = []
    for column in range(width):
        positives = sum(bool(row[column]) for row in labels)
        if positives == 0:
            raise ValueError(f"Training labels contain no positives for class {column}.")
        weights.append((row_count - positives) / positives)
    return weights


def calibrate_thresholds(
    labels: Sequence[Sequence[int]],
    probabilities: Sequence[Sequence[float]],
    beta: float = 2.0,
) -> list[float]:
    """Choose one recall-oriented F-beta threshold per class."""
    import numpy as np

    if not labels or len(labels) != len(probabilities):
        raise ValueError("Labels and probabilities must have the same non-zero row count.")
    if beta <= 0:
        raise ValueError("beta must be greater than zero.")

    y_true = np.asarray(labels, dtype=bool)
    y_prob = np.asarray(probabilities, dtype=np.float64)
    if y_true.ndim != 2 or y_prob.shape != y_true.shape or y_true.shape[1] == 0:
        raise ValueError("Labels and probabilities must have matching, non-empty widths.")

    beta_squared = beta**2
    thresholds = []
    for column in range(y_true.shape[1]):
        truth = y_true[:, column]
        scores = y_prob[:, column]
        positives = int(truth.sum())
        if positives == 0:
            thresholds.append(0.5)
            continue

        candidates = np.unique(np.append(scores, [0.0, 0.5, 1.0]))
        order = np.argsort(-scores, kind="stable")
        sorted_scores = scores[order]
        cumulative_true_positives = np.cumsum(truth[order])
        predicted_counts = np.searchsorted(-sorted_scores, -candidates, side="right")

        true_positives = np.zeros(len(candidates), dtype=np.int64)
        non_empty = predicted_counts > 0
        true_positives[non_empty] = cumulative_true_positives[
            predicted_counts[non_empty] - 1
        ]
        precision = np.divide(
            true_positives,
            predicted_counts,
            out=np.zeros(len(candidates), dtype=np.float64),
            where=predicted_counts > 0,
        )
        recall = true_positives / positives
        denominator = beta_squared * precision + recall
        f_beta = np.divide(
            (1 + beta_squared) * precision * recall,
            denominator,
            out=np.zeros(len(candidates), dtype=np.float64),
            where=denominator > 0,
        )
        best = np.lexsort((-candidates, recall, f_beta))[-1]
        thresholds.append(float(candidates[best]))
    return thresholds


def _seed_everything(seed: int, torch) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_epoch(model, loader, loss_fn, device, torch, optimizer=None, scheduler=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    row_count = 0
    logits_batches = []
    labels_batches = []

    grad_context = torch.enable_grad if training else torch.no_grad
    with grad_context():
        for batch in loader:
            labels = batch.pop("labels").to(device)
            inputs = {key: value.to(device) for key, value in batch.items()}

            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(**inputs).logits
            loss = loss_fn(logits, labels)

            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

            size = labels.shape[0]
            row_count += size
            total_loss += loss.item() * size
            logits_batches.append(logits.detach().cpu().numpy())
            labels_batches.append(labels.detach().cpu().numpy())

    import numpy as np

    return (
        total_loss / row_count,
        np.concatenate(logits_batches),
        np.concatenate(labels_batches),
    )


def _predict_logits(model, loader, device, torch, np):
    model.eval()
    batches = []
    with torch.no_grad():
        for batch in loader:
            batch.pop("labels")
            inputs = {key: value.to(device) for key, value in batch.items()}
            batches.append(model(**inputs).logits.detach().cpu().numpy())
    return np.concatenate(batches)


def run_experiment(
    data_dir: Path,
    text_column: str,
    output_dir: Path,
    model_name: str = "distilbert-base-uncased",
    epochs: int = 3,
    batch_size: int = 16,
    max_length: int = 256,
    learning_rate: float = 2e-5,
    patience: int = 2,
    seed: int = 42,
    device_name: str = "auto",
) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import torch
    from sklearn.metrics import f1_score, precision_recall_fscore_support
    from torch.utils.data import DataLoader, Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    from data.download_data import EU_ALLERGENS

    if text_column not in {"full_text", "menu_only_text"}:
        raise ValueError("text_column must be 'full_text' or 'menu_only_text'.")
    if min(epochs, batch_size, max_length, patience) < 1:
        raise ValueError("epochs, batch_size, max_length and patience must be positive.")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")
    if device_name not in {"auto", "cpu", "cuda"}:
        raise ValueError("device_name must be 'auto', 'cpu' or 'cuda'.")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    device = torch.device(
        "cuda" if device_name == "cuda" or (
            device_name == "auto" and torch.cuda.is_available()
        ) else "cpu"
    )
    _seed_everything(seed, torch)
    np.random.seed(seed)

    splits = {}
    hashes = {}
    for split in ("train", "val", "test"):
        path = data_dir / f"{split}_clean.parquet"
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Run `python -m src.preprocess` after downloading splits."
            )
        frame = pd.read_parquet(path)
        required = {text_column, *EU_ALLERGENS}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        if frame.empty:
            raise ValueError(f"{path} contains no rows.")
        splits[split] = frame
        hashes[split] = _sha256(path)

    train_frame, val_frame, test_frame = (
        splits["train"],
        splits["val"],
        splits["test"],
    )
    weights = compute_positive_weights(
        train_frame[EU_ALLERGENS].to_numpy(dtype=np.float32).tolist()
    )
    pos_weight = torch.tensor(weights, dtype=torch.float32, device=device)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(EU_ALLERGENS),
        problem_type="multi_label_classification",
        id2label=dict(enumerate(EU_ALLERGENS)),
        label2id={label: index for index, label in enumerate(EU_ALLERGENS)},
    ).to(device)

    def collate(rows):
        texts, labels = zip(*rows)
        batch = tokenizer(
            list(texts),
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        )
        batch["labels"] = torch.tensor(labels, dtype=torch.float32)
        return batch

    class MenuDataset(Dataset):
        def __init__(self, frame):
            self.texts = frame[text_column].fillna("").astype(str).tolist()
            self.labels = frame[EU_ALLERGENS].to_numpy(dtype=np.float32)

        def __len__(self):
            return len(self.texts)

        def __getitem__(self, index):
            return self.texts[index], self.labels[index].tolist()

    generator = torch.Generator().manual_seed(seed)
    loaders = {
        split: DataLoader(
            MenuDataset(frame),
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=0,
            collate_fn=collate,
            generator=generator if split == "train" else None,
        )
        for split, frame in splits.items()
    }

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    total_steps = len(loaders["train"]) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * 0.1),
        num_training_steps=total_steps,
    )
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = output_dir / "model"
    history = []
    best_loss = math.inf
    best_state = None
    stale_epochs = 0

    print(f"Training {model_name} on {text_column} with {device}.")
    for epoch in range(1, epochs + 1):
        train_loss, _, _ = _run_epoch(
            model, loaders["train"], loss_fn, device, torch, optimizer, scheduler
        )
        val_loss, _, _ = _run_epoch(model, loaders["val"], loss_fn, device, torch)
        history.append(
            {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss}
        )
        print(
            f"Epoch {epoch}/{epochs}: train_loss={train_loss:.4f}, "
            f"val_loss={val_loss:.4f}"
        )

        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                print(f"Early stopping after epoch {epoch}.")
                break

    if best_state is None:
        raise RuntimeError("Training ended without a best validation checkpoint.")
    model.load_state_dict(best_state)
    model.to(device)

    _, val_logits, val_labels = _run_epoch(
        model, loaders["val"], loss_fn, device, torch
    )
    val_probabilities = 1.0 / (1.0 + np.exp(-np.clip(val_logits, -80, 80)))
    thresholds = calibrate_thresholds(
        val_labels.tolist(), val_probabilities.tolist(), beta=2.0
    )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    inference_started = time.perf_counter()
    test_logits = _predict_logits(model, loaders["test"], device, torch, np)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    inference_seconds = time.perf_counter() - inference_started

    test_labels = test_frame[EU_ALLERGENS].to_numpy(dtype=np.int32)
    test_probabilities = 1.0 / (1.0 + np.exp(-np.clip(test_logits, -80, 80)))
    test_predictions = (test_probabilities >= np.asarray(thresholds)).astype(int)
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        test_labels, test_predictions, average="macro", zero_division=0
    )
    micro_f1 = f1_score(test_labels, test_predictions, average="micro", zero_division=0)

    per_class = []
    for index, allergen in enumerate(EU_ALLERGENS):
        precision, recall, f1, _ = precision_recall_fscore_support(
            test_labels[:, index],
            test_predictions[:, index],
            average="binary",
            zero_division=0,
        )
        per_class.append(
            {
                "allergen": allergen,
                "threshold": thresholds[index],
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "support": int(test_labels[:, index].sum()),
            }
        )

    model.save_pretrained(model_dir, safe_serialization=True)
    tokenizer.save_pretrained(model_dir)
    pd.DataFrame(per_class).to_csv(output_dir / "per_class_metrics.csv", index=False)
    np.save(output_dir / "test_probabilities.npy", test_probabilities)
    np.save(output_dir / "test_labels.npy", test_labels)

    with (output_dir / "thresholds.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "allergens": EU_ALLERGENS,
                "thresholds": thresholds,
                "objective": "F2 (beta=2), calibrated on validation split",
            },
            file,
            indent=2,
        )
    with (output_dir / "training_history.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=["epoch", "train_loss", "val_loss"])
        writer.writeheader()
        writer.writerows(history)

    metrics = {
        "model_name": model_name,
        "text_column": text_column,
        "seed": seed,
        "device": str(device),
        "epochs_requested": epochs,
        "epochs_trained": len(history),
        "batch_size": batch_size,
        "max_length": max_length,
        "learning_rate": learning_rate,
        "patience": patience,
        "best_validation_loss": float(best_loss),
        "threshold_objective": "F2 (beta=2), calibrated on validation split",
        "split_sha256": hashes,
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "micro_f1": float(micro_f1),
        "inference_ms_per_dish": inference_seconds * 1000 / len(test_frame),
        "test_rows": len(test_frame),
        "model_size_mb": sum(
            path.stat().st_size for path in model_dir.rglob("*") if path.is_file()
        )
        / (1024 * 1024),
        "pos_weight": weights,
    }
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    figures = Path("reports/figures")
    figures.mkdir(parents=True, exist_ok=True)
    figure_name = (
        "training_curves.png"
        if text_column == "full_text"
        else "training_curves_menu_only.png"
    )
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(
        [item["epoch"] for item in history],
        [item["train_loss"] for item in history],
        label="Train",
    )
    axis.plot(
        [item["epoch"] for item in history],
        [item["val_loss"] for item in history],
        label="Validation",
    )
    axis.set(title=f"Training curves: {text_column}", xlabel="Epoch", ylabel="BCE loss")
    axis.legend()
    figure.tight_layout()
    figure.savefig(figures / figure_name, dpi=200)
    plt.close(figure)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune a class-weighted DistilBERT allergen classifier."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument(
        "--text-column",
        choices=("full_text", "menu_only_text"),
        default="full_text",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--model-name", default="distilbert-base-uncased")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    output_dir = args.output_dir or Path(f"models/transformer_{args.text_column}")
    result = run_experiment(
        data_dir=args.data_dir,
        text_column=args.text_column,
        output_dir=output_dir,
        model_name=args.model_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_length=args.max_length,
        learning_rate=args.learning_rate,
        patience=args.patience,
        seed=args.seed,
        device_name=args.device,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
