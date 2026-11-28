from src.ambiente import TrashGridEnv
from src.agent import QLearningAgent
from src.logger import ExperimentLogger

class QLearningTrainer:
    def __init__(
        self,
        env: TrashGridEnv,
        agent: QLearningAgent,
        logger: ExperimentLogger,
        num_episodes: int,
    ):
        # O treinador coordena ambiente, agente e logger; cada componente
        # continua responsável por sua própria lógica.
        self.env = env
        self.agent = agent
        self.logger = logger
        self.num_episodes = num_episodes

    def train(self) -> None:
        # Cada episódio reinicia o mapa e os contadores do ambiente. O intervalo
        # começa em 1 para que os registros tenham numeração amigável para leitura.
        for episode in range(1, self.num_episodes + 1):
            state = self.env.reset()
            total_reward = 0.0
            collisions = 0
            done = False

            # Executa interações até o ambiente sinalizar o fim do horizonte.
            while not done:
                # Seleciona uma ação com a política atual, executa-a e recebe
                # a observação seguinte, recompensa e sinal de término.
                action = self.agent.select_action(state)
                next_state, reward, done = self.env.step(action)

                # Aprende a partir da transição (estado, ação, recompensa,
                # próximo estado) antes de avançar para a próxima interação.
                self.agent.update(state, action, reward, next_state)

                # No ambiente, -5.0 identifica uma tentativa de movimento contra
                # uma parede ou contra a borda da grade.
                if reward == -5.0:
                    collisions += 1

                # Acumula o retorno do episódio e prepara o próximo estado atual.
                total_reward += reward
                state = next_state

            # Registra as métricas finais do episódio antes de reduzir a exploração.
            self.logger.log_episode(
                episode=episode,
                total_reward=total_reward,
                trash_collected=self.env.trash_collected,
                total_trash=self.env.total_trash_initial,
                collisions=collisions,
                epsilon=self.agent.epsilon,
            )

            # O epsilon atualizado será usado nas escolhas do episódio seguinte.
            self.agent.decay_epsilon()