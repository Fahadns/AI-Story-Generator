import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_PATH = "model"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Loading Story Generator Model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

model = AutoModelForCausalLM.from_pretrained(MODEL_PATH)

model.to(device)

model.eval()

print("Model Loaded Successfully!")