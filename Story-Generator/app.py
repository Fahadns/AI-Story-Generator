from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from model_loader import model, tokenizer, device

app = FastAPI(title="AI Story Generator API")

# Allow frontend requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # During development
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class StoryRequest(BaseModel):
    prompt: str
    length: str




@app.get("/")
def home():
    return {"message": "Story Generator API Running"}


@app.post("/generate")
def generate_story(request: StoryRequest):

    if request.length == "short":
        max_tokens = 150

    elif request.length == "medium":
        max_tokens = 300

    else:
        max_tokens = 600

    prompt = f"Prompt: {request.prompt}\nStory:"

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=max_tokens,
        temperature=0.9,
        top_p=0.95,
        top_k=50,
        repetition_penalty=1.15,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id,
    )

    story = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    return {
        "story": story
    }