import numpy as np

class QLearningAgent:
    def __init__(self, state_space_shape, n_actions=2, alpha=0.1, gamma=0.95, epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.01):
        # Implémentation From Scratch de la table Q
        self.q_table = np.zeros(state_space_shape + (n_actions,))
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.n_actions = n_actions

    def choose_action(self, state, exploit_only=False):
        if not exploit_only and np.random.rand() < self.epsilon:
            return np.random.randint(self.n_actions) # Exploration
        else:
            return np.argmax(self.q_table[state]) # Exploitation

    def update(self, state, action, reward, next_state):
        best_next_action = np.argmax(self.q_table[next_state])
        td_target = reward + self.gamma * self.q_table[next_state][best_next_action]
        td_error = td_target - self.q_table[state][action]
        # Mise à jour de Bellman
        self.q_table[state][action] += self.alpha * td_error

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)