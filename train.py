from src.dataset import load_npz, create_dataloaders
from src.models.architecture import SimpleCNN
from src.models.training import Trainer

# 1) Charger le dataset
X, y, labels = load_npz("src/data/leapgest_preproc.npz")

# 2) Créer DataLoaders
train_loader, val_loader = create_dataloaders(X, y)

# 3) Charger modèle
model = SimpleCNN(num_classes=len(labels))

# 4) Initialiser Trainer
trainer = Trainer(model, train_loader, val_loader)

# 5) Entraîner
trainer.train(epochs=5)

# 6) Sauvegarder
trainer.save("src/models/simple_cnn.pth")
