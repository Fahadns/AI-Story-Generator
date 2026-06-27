import torch
from transformers import AutoModelForCausalLM

from config import MODEL_NAME
from utils import get_device


def load_model():
    """
    Load the language model and move it to the GPU.
    """

    device = get_device()

    print(f"\nLoading model: {MODEL_NAME}")

    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

    # GPT-2/DistilGPT2 doesn't have a padding token
    model.config.pad_token_id = model.config.eos_token_id

    # Reduce memory usage
    model.gradient_checkpointing_enable()

    model.to(device)

    print("\nModel loaded successfully!")

    return model, device