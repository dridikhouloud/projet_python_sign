# src/api/main.py
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import torch
import torch.nn.functional as F
import numpy as np
from io import BytesIO
from PIL import Image
from src.models.architecture import SimpleCNN
from src.utils.config import CONFIDENCE_THRESHOLD
from src.utils.metrics import confidence_score

app = FastAPI(title="Hand Gesture Recognition API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = SimpleCNN(num_classes=10)
model.load_state_dict(torch.load("src/models/simple_cnn.pth", map_location=torch.device('cpu')))
model.eval()

label_map = {
    0: "01_palm",
    1: "02_l",
    2: "03_fist",
    3: "04_fist_moved",
    4: "05_thumb",
    5: "06_index",
    6: "07_ok",
    7: "08_palm_moved",
    8: "09_c",
    9: "10_down"
}

def preprocess_image(file: UploadFile) -> torch.Tensor:
    img = Image.open(BytesIO(file.file.read())).convert("RGB")
    min_side = min(img.size)
    img = img.crop((0, 0, min_side, min_side))
    img = img.resize((64, 64))
    img = np.array(img).astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    img_tensor = torch.from_numpy(img).unsqueeze(0)
    return img_tensor

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    try:
        img_tensor = preprocess_image(file)
        with torch.no_grad():
            outputs = model(img_tensor)
            probs = F.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probs, 1)
            confidence = confidence.item()
            predicted = predicted.item()

        # Seuil de confiance (ex: 0.7)
        if confidence < 0.7:
            gesture = "unknown"
        else:
            gesture = label_map[predicted]

        return {"gesture": gesture, "confidence": round(confidence, 2)}

    except Exception as e:
        return {"error": str(e)}
