import torch
import json
from torchvision import transforms
from PIL import Image
from ocr_model import KannadaOCRModel

# -------------------------
# PATH CONFIG
# -------------------------
MODEL_PATH = "best_kannada_ocr_model.pth"
MAPPING_PATH = "char_mappings.json"
IMAGE_PATH = "dod_image.jpg"   # your cropped inscription image
# -------------------------

# Load mappings
with open(MAPPING_PATH, "r", encoding="utf-8") as f:
    mappings = json.load(f)

char_to_idx = mappings["char_to_idx"]
idx_to_char = {int(k): v for k, v in mappings["idx_to_char"].items()}
num_classes = len(char_to_idx)

# Load model
device = torch.device("cpu")
model = KannadaOCRModel(num_classes=num_classes)

checkpoint = torch.load(MODEL_PATH, map_location=device)

# ✅ FIXED LINE
model.load_state_dict(checkpoint["model_state_dict"])

model.eval()

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

# Load image
image = Image.open(IMAGE_PATH).convert("RGB")
img_tensor = transform(image).unsqueeze(0)

# Predict
with torch.no_grad():
    output = model(img_tensor)
    pred_idx = torch.argmax(output, dim=1).item()

predicted_char = idx_to_char[pred_idx]

print("\n===============================")
print(f" ✅ Predicted Character: {predicted_char}")
print("===============================\n")
