# Détection de gestes de la main - Projet Python

## Objectif
Reconnaître des gestes simples de la main en temps réel pour des commandes sans contact.

## Stack
- Backend : Python + FastAPI
- Frontend : React
- Deep Learning : PyTorch, OpenCV, Mediapipe

## Structure du projet
- `src/` : code Python (dataset, preprocessing, modèles, API, utils)
- `data/` : dataset LeapGestRecog
- `notebooks/` : notebooks pour exploration, entraînement et évaluation
- `frontend/` : interface React
- `tests/` : tests unitaires
- `docker/` : fichiers Docker si nécessaire

## Instructions
1. Créer et activer l'environnement virtuel.
2. Installer les dépendances avec `pip install -r requirements.txt`.
3. Lancer FastAPI : `uvicorn src.api.main:app --reload`.
4. Lancer React : `cd frontend && npm start`.
