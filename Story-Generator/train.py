from pathlib import Path

def get_latest_checkpoint():
    checkpoint_root = Path("checkpoints")

    if not checkpoint_root.exists():
        return None

    checkpoints = sorted(
        checkpoint_root.glob("epoch_*"),
        key=lambda x: int(x.name.split("_")[1])
    )

    if len(checkpoints) == 0:
        return None

    return checkpoints[-1]
import os
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.amp import autocast, GradScaler
from transformers import default_data_collator
from tqdm import tqdm

from config import (
    NUM_EPOCHS,
    LEARNING_RATE,
    BATCH_SIZE,
    MODEL_DIR,
)

from dataset import load_dataset
from model import load_model


def main():

    # ==========================================
    # Load Dataset
    # ==========================================

    dataset, tokenizer = load_dataset()

    train_loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=default_data_collator,
        num_workers=4,
        pin_memory=True,
    )

    # ==========================================
    # Load Model
    # ==========================================

    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    latest_checkpoint = get_latest_checkpoint()

    if latest_checkpoint:

        print(f"\nResuming from {latest_checkpoint}")

        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(latest_checkpoint)

        model.to(device)

    else:

        model, device = load_model()

    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    scaler = GradScaler(
        "cuda",
        enabled=torch.cuda.is_available()
    )

    model.train()

    # ==========================================
    # Training Loop
    # ==========================================

    for epoch in range(NUM_EPOCHS):

        print(f"\nEpoch {epoch + 1}/{NUM_EPOCHS}")

        running_loss = 0

        progress_bar = tqdm(train_loader)

        for batch in progress_bar:

            batch = {
                k: v.to(device)
                for k, v in batch.items()
            }

            optimizer.zero_grad(set_to_none=True)

            with autocast(
                device_type="cuda",
                enabled=torch.cuda.is_available()
            ):

                outputs = model(**batch)

                loss = outputs.loss

            scaler.scale(loss).backward()

            scaler.step(optimizer)

            scaler.update()

            running_loss += loss.item()

            progress_bar.set_postfix(
                loss=f"{loss.item():.4f}"
            )

        avg_loss = running_loss / len(train_loader)

        print(f"\nAverage Loss : {avg_loss:.4f}")

        # ======================================
        # Save Checkpoint
        # ======================================

        checkpoint_dir = os.path.join(
            "checkpoints",
            f"epoch_{epoch+1}"
        )

        os.makedirs(checkpoint_dir, exist_ok=True)

        model.save_pretrained(checkpoint_dir)

        tokenizer.save_pretrained(checkpoint_dir)

        print(f"Checkpoint saved to {checkpoint_dir}")

    # ==========================================
    # Save Final Model
    # ==========================================

    os.makedirs(MODEL_DIR, exist_ok=True)

    model.save_pretrained(MODEL_DIR)

    tokenizer.save_pretrained(MODEL_DIR)

    print("\nTraining Completed Successfully!")

    print(f"Model saved in '{MODEL_DIR}'")


if __name__ == "__main__":
    main()