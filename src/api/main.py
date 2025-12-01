# src/api/main.py
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import torch
import numpy as np
from io import BytesIO
from PIL import Image
from src.models.architecture import SimpleCNN  # ou GestureCNN selon ton modèle

app = FastAPI(title="Hand Gesture Recognition API")

# Autoriser les requêtes depuis React
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # React par défaut
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Charger le modèle entraîné
model = SimpleCNN(num_classes=10)
model.load_state_dict(torch.load("src/models/simple_cnn.pth", map_location=torch.device('cpu')))
model.eval()

# Mapping index -> nom du geste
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

# Fonction de prétraitement optimisée
def preprocess_image(file: UploadFile) -> torch.Tensor:
    try:
        img = Image.open(BytesIO(file.file.read())).convert("RGB")

        # ⚡ Assurer que l'image est carrée pour éviter les déformations
        min_side = min(img.size)
        img = img.crop((0, 0, min_side, min_side))

        # Redimensionner à la taille exacte utilisée à l'entraînement
        img = img.resize((64, 64))  

        # Convertir en numpy array et normaliser
        img = np.array(img).astype(np.float32) / 255.0

        # Transposer HWC -> CHW
        img = np.transpose(img, (2, 0, 1))

        # Convertir en tensor et ajouter dimension batch
        img_tensor = torch.from_numpy(img).unsqueeze(0)
        return img_tensor
    except Exception as e:
        raise ValueError(f"Erreur prétraitement image: {e}")

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    try:
        img_tensor = preprocess_image(file)

        with torch.no_grad():
            outputs = model(img_tensor)
            _, predicted = torch.max(outputs, 1)

        gesture = label_map[int(predicted.item())]
        return {"gesture": gesture}

    except Exception as e:
        return {"error": str(e)}
