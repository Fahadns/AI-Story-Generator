import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_PATH = "model"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Loading model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

model = AutoModelForCausalLM.from_pretrained(MODEL_PATH)

model.to(device)

model.eval()

print("Story Generator Ready!")

while True:

    prompt = input("\nEnter Prompt (or type exit): ")

    if prompt.lower() == "exit":
        break

    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():

        outputs = model.generate(
            **inputs,

            max_new_tokens=1000,      # was 200

            min_new_tokens=250,      # encourage longer outputs

            temperature=0.9,

            top_p=0.95,

            top_k=50,

            repetition_penalty=1.15,

            do_sample=True,

            no_repeat_ngram_size=3,

            pad_token_id=tokenizer.eos_token_id,

            eos_token_id=None,       # don't stop too early
        )

    story = tokenizer.decode(outputs[0], skip_special_tokens=True)

    print("\n" + "=" * 80)
    print(story)
    print("=" * 80)