# src/models/training.py
#e fichier contient toute la logique d’entraînement du modèle IA, c’est-à-dire :

#✔ Charger les données (X, y → train, val, test)
#✔ Créer les DataLoaders PyTorch
#✔ Définir la boucle d’entraînement
#✔ Calculer la loss + optimiser
#✔ Sauvegarder le modèle entraîné dans src/models/saved/#
# src/models/training.py
import torch
import torch.nn as nn
from torch.optim import Adam

class Trainer:
    def __init__(self, model, train_loader, val_loader, lr=0.001, device=None):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.model.to(self.device)

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = Adam(self.model.parameters(), lr=lr)

    def train_one_epoch(self):
        self.model.train()
        total_loss = 0

        for X, y in self.train_loader:
            X, y = X.to(self.device), y.to(self.device)

            self.optimizer.zero_grad()
            preds = self.model(X)
            loss = self.criterion(preds, y)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()

        return total_loss / len(self.train_loader)

    def evaluate(self):
        self.model.eval()
        correct, total = 0, 0

        with torch.no_grad():
            for X, y in self.val_loader:
                X, y = X.to(self.device), y.to(self.device)

                preds = self.model(X).argmax(dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)

        return correct / total

    def train(self, epochs=5):
        for epoch in range(epochs):
            loss = self.train_one_epoch()
            acc = self.evaluate()
            print(f"Epoch {epoch+1}/{epochs} - Loss: {loss:.4f} - Val Acc: {acc:.4f}")

    def save(self, path):
        torch.save(self.model.state_dict(), path)
        print(f"✔ Modèle sauvegardé dans {path}")
