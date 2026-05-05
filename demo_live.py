import time
import os
import numpy as np
from simulation import TrafficEnvironment
from agent import QLearningAgent

def clear_console():
    # Efface la console pour faire une animation fluide
    os.system('cls' if os.name == 'nt' else 'clear')

def draw_intersection(env, step):
    clear_console()
    print("==================================================")
    print(f"   DÉMONSTRATION LIVE - PAS DE TEMPS : {step}")
    print("==================================================\n")
    
    # Affichage de la phase du feu
    if env.phase == 0:
        print("🚦 ÉTAT DU FEU : [VERT] Nord/Sud  |  [ROUGE] Est/Ouest\n")
    else:
        print("🚦 ÉTAT DU FEU : [ROUGE] Nord/Sud |  [VERT] Est/Ouest\n")

    # Fonction pour dessiner de petites voitures
    def draw_cars(num_cars):
        return "🚗 " * num_cars

    # Affichage des files d'attente
    print("📊 FILES D'ATTENTE :")
    print(f"  Nord  ({env.queues[0]} veh) : {draw_cars(env.queues[0])}")
    print(f"  Sud   ({env.queues[1]} veh) : {draw_cars(env.queues[1])}")
    print(f"  Est   ({env.queues[2]} veh) : {draw_cars(env.queues[2])}")
    print(f"  Ouest ({env.queues[3]} veh) : {draw_cars(env.queues[3])}")
    print("\n--------------------------------------------------")

if __name__ == "__main__":
    print("Entraînement rapide de l'agent (patientez quelques secondes)...")
    
    # 1. On crée un environnement asymétrique (plus visuel pour la démo)
    env = TrafficEnvironment(lambda_ns=0.6, lambda_ew=0.3)
    agent = QLearningAgent(state_space_shape=(5, 5, 5, 5, 2))
    
    # 2. On entraîne l'agent rapidement (pour qu'il soit intelligent pendant la démo)
    for _ in range(1000):
        state = env.reset()
        for _ in range(100):
            action = agent.choose_action(state)
            next_state, reward = env.step(action)
            agent.update(state, action, reward, next_state)
            state = next_state
        agent.decay_epsilon()

    # 3. DÉMONSTRATION LIVE
    print("Entraînement terminé ! Lancement de la simulation live dans 3 secondes...")
    time.sleep(3)
    
    state = env.reset()
    
    # On fait tourner la démo sur 30 pas de temps
    for step in range(1, 31):
        draw_intersection(env, step)
        
        # L'agent choisit la meilleure action (exploit_only=True car l'entraînement est fini)
        action = agent.choose_action(state, exploit_only=True)
        
        if action == 1:
            print(">> L'IA DÉCIDE DE CHANGER LE FEU ! <<")
            time.sleep(1) # On fait une petite pause pour qu'on voit la décision
            
        next_state, reward = env.step(action)
        state = next_state
        
        # On attend 2.25 seconde avant le prochain mouvement pour quand puissent voir
        time.sleep(2.25)
        
    print("\nFin de la démonstration.")