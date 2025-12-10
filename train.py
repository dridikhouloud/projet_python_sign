from src.models.mlflow_logger import MLflowLogger
from src.models.architecture import SimpleCNN
from src.models.training import Trainer
from src.dataset import load_npz, create_dataloaders
from src.utils.config import BATCH_SIZE, EPOCHS
from src.utils.metrics import classification_metrics

# Charger données
X, y, labels = load_npz("src/data/leapgest_preproc.npz")

# ✅ DataLoaders corrigés
train_loader, val_loader = create_dataloaders(X, y, batch_size=32)

# Modèle
model = SimpleCNN(num_classes=len(labels))
trainer = Trainer(model, train_loader, val_loader)

epochs = 5

# ✅ MLflow
logger = MLflowLogger()
logger.start_run(model, trainer, epochs)

for epoch in range(epochs):
    loss = trainer.train_one_epoch()
    acc = trainer.evaluate()
    logger.log_epoch(epoch, loss, acc)

logger.log_model()
logger.end_run()

trainer.save("src/models/simple_cnn.pth")
