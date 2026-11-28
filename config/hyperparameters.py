from dataclasses import dataclass

@dataclass(frozen=True)
class ExperimentConfig:
    # Ambiente
    grid_size: int = 50
    trash_density: float = 0.20      # 20% das células livres iniciam com lixo
    wall_density: float = 0.10       # 10% de obstáculos internos (além das bordas)
    H: int = 1000                      # Número de passos por episódio
    seed: int = 7

    # Agente (Q-Learning)
    S: int = 162
    A: int = 7
    alpha: float = 0.1               # Taxa de aprendizado
    gamma: float = 0.825             # Fator de desconto escolhido
    epsilon_start: float = 1.0       # Exploração inicial
    epsilon_min: float = 0.05        # Exploração residual
    epsilon_decay: float = 0.995     # Decaimento por episódio
    K: int = 500                       # Número de Episódios