# src/models/mlflow_logger.py
import mlflow
import mlflow.pytorch
import torch

class MLflowLogger:
    def __init__(self, experiment_name="HandGestureRecognition"):
        mlflow.set_experiment(experiment_name)

    def start_run(self, model, trainer, epochs):
        self.model = model
        self.trainer = trainer

        mlflow.start_run()

        # 📌 Enregistrer les paramètres
        mlflow.log_param("epochs", epochs)
        mlflow.log_param("learning_rate", trainer.optimizer.param_groups[0]["lr"])
        mlflow.log_param("batch_size", trainer.train_loader.batch_size)
        mlflow.log_param("loss_function", "CrossEntropyLoss")
        mlflow.log_param("architecture", model.__class__.__name__)

    def log_epoch(self, epoch, loss, accuracy):
        # 📊 Enregistrer métriques par epoch
        mlflow.log_metric("train_loss", loss, step=epoch)
        mlflow.log_metric("val_accuracy", accuracy, step=epoch)

    def log_model(self):
        # 📦 Sauvegarder le modèle entraîné
        mlflow.pytorch.log_model(self.model, artifact_path="model")

    def end_run(self):
        mlflow.end_run()
