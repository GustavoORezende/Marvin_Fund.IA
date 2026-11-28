import numpy as np
from config.hyperparameters import ExperimentConfig

class QLearningAgent:
    def __init__(
        self,
       config: ExperimentConfig
    ):
        # Obtém as dimensões do problema e os parâmetros da equação de atualização
        # a partir da configuração central do experimento.
        self.num_states = config.S
        self.num_actions = config.A
        self.alpha = config.alpha
        self.gamma = config.gamma

        # epsilon controla a probabilidade de explorar. Ele começa alto para que o
        # agente conheça o ambiente e decresce a cada episódio até epsilon_min.
        self.epsilon = config.epsilon_start
        self.epsilon_min = config.epsilon_min
        self.epsilon_decay = config.epsilon_decay

        # Usa o mesmo gerador configurado pelo experimento para tornar as escolhas
        # aleatórias reproduzíveis quando todas as sementes forem fixadas.
        self.rng = np.random.default_rng(config.seed)

        # Cada linha representa um estado observado e cada coluna representa uma
        # ação possível; valores zero correspondem a pares ainda não aprendidos.
        self.q_table = np.zeros((self.num_states, self.num_actions), dtype=np.float64)

    def select_action(self, state: int) -> int:
        """
        Política e-greedy (Eq. 4):
        - Com probabilidade e, escolhe uma ação aleatória uniforme em A.
        - Com probabilidade 1 - e, escolhe argmax_a Q(s, a) com desempate aleatório.
        """
        # Sorteia uma ação sem usar a Q-table: esta ramificação promove exploração
        # e permite descobrir resultados ainda não registrados.
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.num_actions))

        # Na fase gulosa, considera apenas as ações com maior valor para o estado.
        # np.isclose evita que diferenças numéricas mínimas sejam tratadas como
        # ações diferentes em empate; flatnonzero identifica todos os máximos.
        q_values = self.q_table[state]
        max_q = np.max(q_values)
        best_actions = np.flatnonzero(np.isclose(q_values, max_q))
        return int(self.rng.choice(best_actions))

    def update(self, state: int, action: int, reward: float, next_state: int) -> None:
        """
        Atualização Q-Learning tabular conforme Eq. (2):
        Q(s, a) <- (1 - alpha) * Q(s, a) + alpha * [r + gamma * max_{a'} Q(s', a')]
        """
        # A recompensa imediata é somada ao valor futuro máximo esperado em s'.
        # gamma pondera a importância das recompensas futuras.
        best_next_q = np.max(self.q_table[next_state])
        td_target = reward + self.gamma * best_next_q

        # alpha define quanto da diferença entre o alvo temporal e o valor atual
        # será incorporado pela tabela Q nesta interação.
        self.q_table[state, action] = (
            (1.0 - self.alpha) * self.q_table[state, action]
            + self.alpha * td_target
        )

    def decay_epsilon(self) -> None:
        """Reduz gradualmente a taxa de exploração ao final de cada episódio."""
        # Multiplicar por epsilon_decay aproxima epsilon de zero; max preserva
        # uma taxa mínima de exploração para evitar convergência puramente gulosa.
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)