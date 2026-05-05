import numpy as np

class TrafficEnvironment:
    def __init__(self, lambda_ns=0.3, lambda_ew=0.3, max_queue=4):
        self.lambda_ns = lambda_ns
        self.lambda_ew = lambda_ew
        self.max_queue = max_queue
        self.reset()

    def reset(self):
        # Files d'attente: [Nord, Sud, Est, Ouest]
        self.queues = np.zeros(4, dtype=int)
        self.phase = 0 # 0: Vert Nord/Sud, 1: Vert Est/Ouest
        return self._get_state()

    def _get_state(self):
        # Discrétisation des files à 'max_queue' pour limiter l'espace d'états
        q_discrete = np.clip(self.queues, 0, self.max_queue)
        return tuple(q_discrete) + (self.phase,)

    def step(self, action):
        # Action: 0 = Maintenir, 1 = Changer
        penalty = 0
        if action == 1:
            self.phase = 1 - self.phase
            penalty = 2 # Pénalité modélisant le temps perdu de la phase orange
            
        # 1. Arrivées aléatoires (Processus de Poisson)
        arrivals = np.random.poisson([self.lambda_ns, self.lambda_ns, self.lambda_ew, self.lambda_ew])
        self.queues += arrivals

        # 2. Écoulement du trafic (Départs)
        departures = np.zeros(4, dtype=int)
        if self.phase == 0:
            departures[0] = min(self.queues[0], 2) # 2 voitures passent par pas de temps
            departures[1] = min(self.queues[1], 2)
        else:
            departures[2] = min(self.queues[2], 2)
            departures[3] = min(self.queues[3], 2)
            
        self.queues -= departures

        # 3. Calcul de la récompense (Minimiser l'attente globale)
        reward = -np.sum(self.queues) - penalty
        
        return self._get_state(), reward