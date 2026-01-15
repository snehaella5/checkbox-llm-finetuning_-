from fastapi import FastAPI, UploadFile
from PIL import Image
import torch
from transformers import CLIPProcessor, CLIPModel
import io

app = FastAPI()

labels = ["checked", "unchecked", "ambiguous"]
device = "cuda" if torch.cuda.is_available() else "cpu"

model = CLIPModel.from_pretrained("checkbox_model1").to(device)
processor = CLIPProcessor.from_pretrained("checkbox_model1")

@app.post("/predict")
async def predict(file: UploadFile):
    image = Image.open(io.BytesIO(await file.read())).convert("RGB")
    inputs = processor(text=labels, images=image, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    probs = outputs.logits_per_image.softmax(dim=1)
    return {"prediction": labels[probs.argmax().item()]}

