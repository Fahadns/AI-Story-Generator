import os
import pandas as pd
from datasets import Dataset, load_from_disk
from transformers import AutoTokenizer

from config import (
    MODEL_NAME,
    DATASET_PATH,
    DATASET_SIZE,
    MAX_LENGTH,
)

CACHE_DIR = "tokenized_dataset"


def load_dataset():

    # ---------------------------------------------------
    # Load cached dataset if available
    # ---------------------------------------------------

    if os.path.exists(CACHE_DIR):

        print("Loading cached dataset...")

        dataset = load_from_disk(CACHE_DIR)

        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

        tokenizer.pad_token = tokenizer.eos_token

        return dataset, tokenizer

    # ---------------------------------------------------
    # Read CSV
    # ---------------------------------------------------

    print("Reading dataset...")

    df = pd.read_csv(DATASET_PATH)

    df = df.head(DATASET_SIZE)

    dataset = Dataset.from_pandas(df)

    print("Dataset Size:", len(dataset))

    # ---------------------------------------------------
    # Tokenizer
    # ---------------------------------------------------

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    tokenizer.pad_token = tokenizer.eos_token

    # ---------------------------------------------------
    # Tokenization
    # ---------------------------------------------------

    def tokenize(batch):

        tokens = tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
        )

        tokens["labels"] = tokens["input_ids"].copy()

        return tokens

    print("Tokenizing dataset...")

    dataset = dataset.map(
        tokenize,
        batched=True,
        remove_columns=["text"],
    )

    # ---------------------------------------------------
    # Save tokenized dataset
    # ---------------------------------------------------

    dataset.save_to_disk(CACHE_DIR)

    print("Dataset cached successfully!")

    return dataset, tokenizer