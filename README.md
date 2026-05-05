# Projet IAD - Partie 1 : Gestion intelligente du trafic

**Lien vers le dépôt Git :** [https://github.com/devrituals/projet_IAD]

## Membres du groupe
- AMEJJOUD ABDELBAR
- ALHEYANE ISMAIL
- DADDA HASSAN

## Installation
Nécessite Python 3.x, NumPy et Matplotlib.
pip install numpy matplotlib

## Structure du code
- `simulation.py` : Module de l'environnement MDP.
- `agent.py` : Module de l'agent Q-Learning (from scratch).
- `train.py` : Script d'entraînement (génère les courbes et sauvegarde les modèles .npy).
- `evaluate.py` : Script d'évaluation distinct (charge les modèles et teste la politique).
- `demo_live.py` : Visualisation ASCII en temps réel pour la soutenance.

## Exécution
1. Entraîner l'agent et générer les courbes PNG :
python train.py

2. Évaluer les performances du modèle entraîné :
python evaluate.py

3. Lancer la démonstration visuelle :
python demo_live.py