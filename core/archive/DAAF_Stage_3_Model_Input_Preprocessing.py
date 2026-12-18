# ============================================================
# DAAF SENTIMENT ANALYSIS
# STAGE 3: MODEL INPUT PREPROCESSING
#
# Run this script AFTER your TweetEval cleaning stage.
#
# It expects these cleaned CSV files in the same folder:
#   train_clean.csv
#   validation_clean.csv
#   test_clean.csv
#
# Each CSV must contain: text, label
#
# This script does not clean the tweets again. It prepares:
#   - VADER-ready text CSV files
#   - DistilBERT input_ids and attention_mask tensors
#   - PyTorch datasets and DataLoaders (during execution)
#   - Saved tokenizer and metadata
# ============================================================

import os
import json
import torch
import pandas as pd

from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer


# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------

MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 128
BATCH_SIZE = 32
INPUT_DIR = "."
OUTPUT_DIR = "daaf_model_inputs"

LABEL_NAMES = {
    0: "negative",
    1: "neutral",
    2: "positive"
}

os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", DEVICE)
print("Tokenizer:", MODEL_NAME)


# ------------------------------------------------------------
# 2. LOAD EXISTING PREPROCESSED DATA
# ------------------------------------------------------------

def load_clean_split(split_name):
    file_path = os.path.join(INPUT_DIR, f"{split_name}_clean.csv")

    if not os.path.isfile(file_path):
        raise FileNotFoundError(
            f"Cannot find {file_path}. Export your already-cleaned "
            f"{split_name} DataFrame as {split_name}_clean.csv first."
        )

    frame = pd.read_csv(file_path)

    required_columns = {"text", "label"}
    if not required_columns.issubset(frame.columns):
        raise ValueError(
            f"{file_path} must contain columns: text and label."
        )

    if frame["text"].isna().any():
        raise ValueError(f"Missing tweet text found in {file_path}.")

    if frame["label"].isna().any():
        raise ValueError(f"Missing labels found in {file_path}.")

    frame["text"] = frame["text"].astype(str)
    frame["label"] = pd.to_numeric(
        frame["label"], errors="raise"
    ).astype("int64")

    if not frame["label"].isin(LABEL_NAMES.keys()).all():
        raise ValueError(
            f"Invalid sentiment labels in {file_path}. "
            "Expected 0=negative, 1=neutral, 2=positive."
        )

    if (frame["text"].str.strip() == "").any():
        raise ValueError(
            f"Empty tweets found in {file_path}. "
            "Inspect the completed cleaning output."
        )

    frame["sentiment"] = frame["label"].map(LABEL_NAMES)

    print(f"{split_name}: {len(frame):,} records loaded and validated.")
    return frame.reset_index(drop=True)


splits = {
    "train": load_clean_split("train"),
    "validation": load_clean_split("validation"),
    "test": load_clean_split("test")
}


# ------------------------------------------------------------
# 3. PREPARE VADER INPUT FILES
# ------------------------------------------------------------

for split_name, frame in splits.items():
    vader_frame = frame[["text", "label", "sentiment"]].copy()
    vader_frame.rename(columns={"text": "vader_text"}, inplace=True)

    output_path = os.path.join(
        OUTPUT_DIR, f"{split_name}_vader_input.csv"
    )
    vader_frame.to_csv(output_path, index=False)
    print("Saved VADER input:", output_path)


# ------------------------------------------------------------
# 4. LOAD DISTILBERT TOKENIZER
# ------------------------------------------------------------

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("\nDistilBERT tokenizer loaded.")
print("Vocabulary size:", tokenizer.vocab_size)


# ------------------------------------------------------------
# 5. TOKENIZE EACH DATASET SPLIT
# ------------------------------------------------------------

tokenized_data = {}

for split_name, frame in splits.items():
    texts = frame["text"].tolist()
    labels = frame["label"].tolist()

    encoded = tokenizer(
        texts,
        max_length=MAX_LENGTH,
        padding="max_length",
        truncation=True,
        return_attention_mask=True,
        return_tensors="pt"
    )

    tokenized_data[split_name] = {
        "input_ids": encoded["input_ids"],
        "attention_mask": encoded["attention_mask"],
        "labels": torch.tensor(labels, dtype=torch.long)
    }

    print(f"\n{split_name.upper()} TOKENIZATION")
    print("Samples:", len(texts))
    print("Input IDs shape:", tuple(encoded["input_ids"].shape))
    print("Attention mask shape:", tuple(encoded["attention_mask"].shape))


# ------------------------------------------------------------
# 6. PYTORCH DATASET
# ------------------------------------------------------------

class TweetEvalTorchDataset(Dataset):
    def __init__(self, encoded_data):
        self.input_ids = encoded_data["input_ids"]
        self.attention_mask = encoded_data["attention_mask"]
        self.labels = encoded_data["labels"]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {
            "input_ids": self.input_ids[index],
            "attention_mask": self.attention_mask[index],
            "labels": self.labels[index]
        }


train_dataset = TweetEvalTorchDataset(tokenized_data["train"])
validation_dataset = TweetEvalTorchDataset(tokenized_data["validation"])
test_dataset = TweetEvalTorchDataset(tokenized_data["test"])


# ------------------------------------------------------------
# 7. DATALOADERS
# ------------------------------------------------------------

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("\nPyTorch datasets and DataLoaders created.")
print("Train:", len(train_dataset))
print("Validation:", len(validation_dataset))
print("Test:", len(test_dataset))


# ------------------------------------------------------------
# 8. SAVE TOKENIZED TENSORS
# ------------------------------------------------------------

for split_name, encoded in tokenized_data.items():
    output_path = os.path.join(
        OUTPUT_DIR, f"{split_name}_distilbert.pt"
    )

    torch.save(encoded, output_path)
    print("Saved DistilBERT tensors:", output_path)


# ------------------------------------------------------------
# 9. SAVE TOKENIZER AND METADATA
# ------------------------------------------------------------

tokenizer_dir = os.path.join(OUTPUT_DIR, "tokenizer")
tokenizer.save_pretrained(tokenizer_dir)

metadata = {
    "model_name": MODEL_NAME,
    "max_length": MAX_LENGTH,
    "batch_size": BATCH_SIZE,
    "label_mapping": {
        str(key): value for key, value in LABEL_NAMES.items()
    },
    "splits": {
        name: len(frame) for name, frame in splits.items()
    }
}

metadata_path = os.path.join(OUTPUT_DIR, "metadata.json")

with open(metadata_path, "w", encoding="utf-8") as file:
    json.dump(metadata, file, indent=4)

print("Saved tokenizer:", tokenizer_dir)
print("Saved metadata:", metadata_path)


# ------------------------------------------------------------
# 10. INSPECT ONE BATCH
# ------------------------------------------------------------

sample_batch = next(iter(train_loader))

print("\nSAMPLE TRAINING BATCH")
print("Input IDs:", tuple(sample_batch["input_ids"].shape))
print("Attention mask:", tuple(sample_batch["attention_mask"].shape))
print("Labels:", tuple(sample_batch["labels"].shape))

first_label = sample_batch["labels"][0].item()
print("First sample label:", LABEL_NAMES[first_label])

print(
    "First sample tokens:",
    tokenizer.convert_ids_to_tokens(
        sample_batch["input_ids"][0].tolist()
    )
)


# ------------------------------------------------------------
# 11. COMPLETION SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 55)
print("STAGE 3: MODEL INPUT PREPROCESSING COMPLETED")
print("=" * 55)
print("VADER input files: READY")
print("DistilBERT tokenization: READY")
print("Input IDs: READY")
print("Attention masks: READY")
print("PyTorch datasets: READY")
print("DataLoaders: READY")
print("Output directory:", os.path.abspath(OUTPUT_DIR))
print("=" * 55)
