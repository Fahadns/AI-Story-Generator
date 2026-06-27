from model import load_model

model, device = load_model()

print(model.__class__.__name__)
print(device)