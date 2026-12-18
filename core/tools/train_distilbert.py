"""Fine-tune DistilBERT outside Jupyter (same code path as the Stage 4 notebook).

Usage:  python core/tools/train_distilbert.py
Writes Stage_4_Sentiment_Engines/results/models/distilbert/best_model/ and Stage_4_Sentiment_Engines/results/models/distilbert/training_history.json.
The Stage 4 notebook calls the same ``train_distilbert`` function and reuses the
checkpoint if it already exists (``reuse_existing_checkpoint`` in model_config.json).

Optional overrides for tuning runs (defaults come from core/configs/model_config.json):
    python core/tools/train_distilbert.py --output-dir Stage_4_Sentiment_Engines/results/models/distilbert_v2 \\
        --learning-rate 3e-5 --max-epochs 5 --class-weights sqrt
Write tuning runs to their own --output-dir so the current model is not replaced.
Interrupted runs resume when re-run with the same arguments.
"""

import argparse
from pathlib import Path

from daaf.bert_branch import BEST_MODEL_DIRNAME, TokenizedTweetDataset, load_tokenizer, train_distilbert
from daaf.config import get_paths

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, help="default: Stage_4_Sentiment_Engines/results/models/distilbert")
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--class-weights", choices=["balanced", "sqrt"],
                        help="weight the training loss by inverse class frequency")
    args = parser.parse_args()

    overrides = {k: v for k, v in {"learning_rate": args.learning_rate, "max_epochs": args.max_epochs,
                                   "class_weights": args.class_weights}.items() if v is not None}
    paths = get_paths()
    output_dir = args.output_dir or paths.models_distilbert
    mi = paths.data_model_inputs / "distilbert"
    train_ds = TokenizedTweetDataset.from_file(mi / "train_tokenized.pt")
    val_ds = TokenizedTweetDataset.from_file(mi / "validation_tokenized.pt")
    result = train_distilbert(train_ds, val_ds, output_dir=output_dir, overrides=overrides,
                              progress=lambda m: print(m, flush=True))
    load_tokenizer(mi / "tokenizer").save_pretrained(str(Path(output_dir) / BEST_MODEL_DIRNAME))
    best = result.history[result.best_epoch - 1] if result.history else {}
    print("best epoch:", result.best_epoch, "| best validation macro F1:", round(result.best_validation_macro_f1, 4),
          "| validation accuracy:", round(best.get("validation_accuracy", float("nan")), 4))
