import numpy as np
import matplotlib.pyplot as plt
from simulation import TrafficEnvironment
from agent import QLearningAgent

def run_baseline(env, episodes=500, steps=100):
    rewards = []
    for _ in range(episodes):
        env.reset()
        episode_reward = 0
        for t in range(steps):
            action = 1 if t % 5 == 0 else 0
            _, reward = env.step(action)
            episode_reward += reward
        rewards.append(episode_reward)
    return rewards

def train_qlearning(env, agent, episodes=500, steps=100):
    rewards = []
    for _ in range(episodes):
        state = env.reset()
        episode_reward = 0
        for _ in range(steps):
            action = agent.choose_action(state)
            next_state, reward = env.step(action)
            agent.update(state, action, reward, next_state)
            state = next_state
            episode_reward += reward
        agent.decay_epsilon()
        rewards.append(episode_reward)
    return rewards

def plot_results(q_rewards, baseline_rewards, title, filename):
    plt.figure(figsize=(10, 5))
    window = 20
    q_smooth = np.convolve(q_rewards, np.ones(window)/window, mode='valid')
    base_smooth = np.convolve(baseline_rewards, np.ones(window)/window, mode='valid')
    
    plt.plot(q_smooth, label='Agent Q-Learning', color='blue')
    plt.plot(base_smooth, label='Baseline (Feu fixe)', color='orange', linestyle='--')
    plt.title(title)
    plt.xlabel('Épisodes')
    plt.ylabel('Récompense cumulée (lissée)')
    plt.legend()
    plt.grid(True)
    plt.savefig(filename)
    print(f"Courbe sauvegardée : {filename}")
    plt.close()

if __name__ == "__main__":
    # Entraînement Scénario Équilibré
    print("Entraînement Scénario 1 : Équilibré...")
    env_eq = TrafficEnvironment(lambda_ns=0.3, lambda_ew=0.3)
    agent_eq = QLearningAgent(state_space_shape=(5, 5, 5, 5, 2))
    base_rw_eq = run_baseline(env_eq)
    q_rw_eq = train_qlearning(env_eq, agent_eq)
    plot_results(q_rw_eq, base_rw_eq, 'Comparaison - Trafic Équilibré', 'convergence_equilibree.png')
    np.save('q_table_eq.npy', agent_eq.q_table) # SAUVEGARDE DU MODELE

    # Entraînement Scénario Asymétrique
    print("Entraînement Scénario 2 : Asymétrique...")
    env_asy = TrafficEnvironment(lambda_ns=0.6, lambda_ew=0.1)
    agent_asy = QLearningAgent(state_space_shape=(5, 5, 5, 5, 2))
    base_rw_asy = run_baseline(env_asy)
    q_rw_asy = train_qlearning(env_asy, agent_asy)
    plot_results(q_rw_asy, base_rw_asy, 'Comparaison - Trafic Asymétrique', 'convergence_asymetrique.png')
    np.save('q_table_asy.npy', agent_asy.q_table) # SAUVEGARDE DU MODELE
    print("Entraînement terminé. Modèles sauvegardés.")