import os
import pandas as pd
from datasets import load_dataset
import pandas as pd

dataset = load_dataset("euclaise/writingprompts")

texts = []

for row in dataset["train"]:
    texts.append({
        "text": f"Prompt: {row['prompt']}\nStory: {row['story']}"
    })

df = pd.DataFrame(texts)

import os
import pandas as pd

# Create the dataset folder if it doesn't exist
os.makedirs("dataset", exist_ok=True)

# Save the CSV
df.to_csv("dataset/stories.csv", index=False)

print("Dataset saved successfully!")
print(df.head())