import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image

labels = ["checked", "unchecked", "ambiguous"]

device = "cuda" if torch.cuda.is_available() else "cpu"
model = CLIPModel.from_pretrained("checkbox_model1").to(device)
processor = CLIPProcessor.from_pretrained("checkbox_model1")

def predict(image_path):
    image = Image.open(image_path).convert("RGB")
    inputs = processor(text=labels, images=image, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    probs = outputs.logits_per_image.softmax(dim=1)
    return labels[probs.argmax().item()]

print(predict("sample_checkbox.png"))
