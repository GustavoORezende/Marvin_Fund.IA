import numpy as np
from enum import IntEnum
from typing import Tuple
from config.hyperparameters import ExperimentConfig

class Cell(IntEnum):
    # Cada célula da grade pode estar limpa, conter lixo ou ser uma parede.
    # Os valores inteiros também são usados na codificação do estado observado.
    CLEAN = 0
    TRASH = 1
    WALL = 2

class Action(IntEnum):
    # Identificadores das ações disponíveis ao agente.
    # RANDOM é resolvida em uma direção cardinal aleatória dentro de step().
    NORTH = 0
    SOUTH = 1
    EAST = 2
    WEST = 3
    RANDOM = 4
    STAY = 5
    COLLECT = 6

class TrashGridEnv:
    """Simula o ambiente da grade em que o agente percebe e modifica células."""
    def __init__(
        self,
       config: ExperimentConfig
    ):
        # Esses atributos são copiados da configuração para que o ambiente
        # mantenha seu próprio estado de episódio e suas regras de execução.
        self.grid_size = config.grid_size
        self.trash_density = config.trash_density
        self.wall_density = config.wall_density
        self.max_steps = config.H
        self.rng = np.random.default_rng(config.seed)

        # Converte uma ação cardinal em deslocamento no índice da matriz (linha, coluna).
        # Valores negativos movem para cima/esquerda; positivos movem para baixo/direita.
        self._deltas = {
            Action.NORTH: (0, -1),
            Action.SOUTH: (0, 1),
            Action.EAST: (1, 0),
            Action.WEST: (-1, 0),
        }

        # grid representa o mundo inteiro, agent_pos indica a visão local do agente
        # e os contadores controlam o progresso e o resultado do episódio atual.
        self.grid: np.ndarray = np.zeros((self.grid_size, self.grid_size), dtype=np.int8)
        self.agent_pos: Tuple[int, int] = (0, 0)
        self.current_step: int = 0
        self.total_trash_initial: int = 0
        self.trash_collected: int = 0

    def _generate_map(self) -> None:
        """Gera a grade 50x50 com paredes internas e lixo distribuído aleatoriamente."""
        # Cada episódio começa com uma grade nova, sem restos de paredes ou lixo
        # do episódio anterior.
        self.grid.fill(Cell.CLEAN)

        # Usa máscaras aleatórias para distribuir paredes; não há garantia de que
        # todas as regiões da grade permaneçam conectadas.
        wall_mask = self.rng.random((self.grid_size, self.grid_size)) < self.wall_density
        self.grid[wall_mask] = Cell.WALL

        # O agente começa em (0, 0), então essa posição não pode ser parede.
        # Ela continua elegível para receber lixo na distribuição abaixo.
        self.grid[0, 0] = Cell.CLEAN

        # Calcula o número de lixos sobre as células disponíveis e sorteia posições
        # sem reposição, evitando duas peças de lixo na mesma célula.
        clean_positions = np.argwhere(self.grid == Cell.CLEAN)
        num_trash = int(len(clean_positions) * self.trash_density)
        trash_indices = self.rng.choice(len(clean_positions), size=num_trash, replace=False)

        for idx in trash_indices:
            r, c = clean_positions[idx]
            self.grid[r, c] = Cell.TRASH

        self.total_trash_initial = num_trash

    def reset(self) -> int:
        """Reinicia o ambiente para um novo episódio de horizonte fixo."""
        # O início sempre será na extremidade superior esquerda do mapa
        self._generate_map()
        self.current_step = 0
        self.trash_collected = 0
        self.agent_pos = (0,0)
        
        return self._get_state()

    def _get_cell_perception(self, x: int, y: int) -> int:
        """Retorna o conteúdo da célula ou WALL se estiver fora das bordas da grade."""
        # Fora da grade é tratado como parede para impedir que o agente saia do mundo.
        if x < 0 or x >= self.grid_size or y < 0 or y >= self.grid_size:
            return int(Cell.WALL)
        return int(self.grid[x, y])

    def _get_state(self) -> int:
        """
        Codifica a percepção local (c_atual, c_norte, c_sul, c_leste, c_oeste)
        em um índice único s in [0, 161] (base mista: 2 x 3^4).
        """
        x, y = self.agent_pos
        # O agente não ocupa parede, portanto a célula atual possui apenas 0 ou 1.
        x_curr = int(self.grid[x, y])  # 0 (CLEAN) ou 1 (TRASH)
        x_n = self._get_cell_perception(x - 1, y)
        x_s = self._get_cell_perception(x + 1, y)
        x_e = self._get_cell_perception(x, y + 1)
        x_w = self._get_cell_perception(x, y - 1)

        # Cada vizinho pode assumir três valores (CLEAN, TRASH ou WALL).
        # A expressão usa base 3 em ordem fixa e reserva 81 índices para cada
        # possível estado da célula atual, permitindo indexação direta na Q-table.
        neighbors_code = ((x_n * 3 + x_s) * 3 + x_e) * 3 + x_w
        state_id = x_curr * 81 + neighbors_code
        return state_id

    def step(self, action: int) -> Tuple[int, float, bool]:
        """
        Executa a função de transição T(s, a, s') e retorna (s', x, horizonte_atingido).
        """
        # O passo é contabilizado antes da ação, pois o horizonte deve incluir
        # a última ação realizada mesmo que ela termine o episódio.
        self.current_step += 1
        act = Action(action)
        x, y = self.agent_pos
        reward = 0.0

        # Resolve ação estocástica sorteando uma das 4 direções cardeais (p = 1/4)
        if act == Action.RANDOM:
            act = Action(self.rng.integers(0, 4))

        if act in self._deltas:
            dx, dy = self._deltas[act]
            nx, ny = x + dx, y + dy

            if self._get_cell_perception(nx, ny) == Cell.WALL:
                # Colisão com parede ou borda: a posição não muda e o episódio
                # penaliza a tentativa, mantendo o estado anterior.
                reward = -5.0
            else:
                self.agent_pos = (nx, ny)
                reward = 0.0

        elif act == Action.STAY:
            reward = 0.0

        elif act == Action.COLLECT:
            if self.grid[x, y] == Cell.TRASH:
                # Coletar transforma o conteúdo da célula em CLEAN e atualiza
                # separadamente o progresso do episódio e a recompensa positiva.
                self.grid[x, y] = Cell.CLEAN
                self.trash_collected += 1
                reward = 10.0
            else:
                # A penalização evita que o agente repita COLLECT em células vazias.
                reward = -1.0

        # Observação pós-ação e término por horizonte: reinício só é feito por reset().
        next_state = self._get_state()
        done = self.current_step >= self.max_steps
        return next_state, reward, done