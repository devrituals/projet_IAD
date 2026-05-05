import numpy as np
from simulation import TrafficEnvironment
from agent import QLearningAgent

def evaluate_agent(env, agent, episodes=100, steps=100):
    total_rewards = []
    for _ in range(episodes):
        state = env.reset()
        episode_reward = 0
        for _ in range(steps):
            # L'agent n'apprend plus, il EXPLOITE uniquement ce qu'il sait
            action = agent.choose_action(state, exploit_only=True)
            next_state, reward = env.step(action)
            state = next_state
            episode_reward += reward
        total_rewards.append(episode_reward)
    return np.mean(total_rewards)

if __name__ == "__main__":
    print("=== ÉVALUATION DES AGENTS ENTRAÎNÉS ===")
    
    # 1. Évaluation Asymétrique (On charge le modèle sauvegardé)
    env_asy = TrafficEnvironment(lambda_ns=0.6, lambda_ew=0.1)
    agent_asy = QLearningAgent(state_space_shape=(5, 5, 5, 5, 2))
    
    try:
        agent_asy.q_table = np.load('q_table_asy.npy')
        score = evaluate_agent(env_asy, agent_asy)
        print(f"Score moyen de l'agent sur trafic Asymétrique (100 épisodes) : {score:.2f}")
    except FileNotFoundError:
        print("Erreur : Le modèle 'q_table_asy.npy' n'existe pas. Lancez d'abord train.py")