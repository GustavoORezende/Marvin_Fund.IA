import csv
from pathlib import Path
import numpy as np

class ExperimentLogger:
    def __init__(self, output_dir: str = "results"):
        # Mantém os dados em memória durante o experimento e prepara a pasta
        # de destino, criando também diretórios intermediários se necessário.
        self.output_path = Path(output_dir)
        self.output_path.mkdir(parents=True, exist_ok=True)
        self.records = []

    def log_episode(
        self,
        episode: int,
        total_reward: float,
        trash_collected: int,
        total_trash: int,
        collisions: int,
        epsilon: float,
    ) -> None:
        # Registra uma linha de métricas por episódio. Se não havia lixo no mapa,
        # a taxa é definida como zero para evitar divisão por zero.
        collection_rate = (trash_collected / total_trash * 100.0) if total_trash > 0 else 0.0
        self.records.append({
            "episode": episode,
            # Arredondamentos mantêm o CSV compacto e facilitam a leitura dos resultados.
            "total_reward": round(total_reward, 2),
            "trash_collected": trash_collected,
            "total_trash": total_trash,
            "collection_rate_pct": round(collection_rate, 2),
            "collisions": collisions,
            "epsilon": round(epsilon, 4),
        })

    def save_csv(self, filename: str = "training_metrics.csv") -> Path:
        filepath = self.output_path / filename
        # Sem episódios registrados, devolve o caminho pretendido sem criar
        # um CSV vazio ou sem cabeçalho.
        if not self.records:
            return filepath
        # Usa as chaves do primeiro registro como colunas e grava todos os
        # episódios; newline="" evita linhas em branco extras em algumas plataformas.
        with open(filepath, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.records[0].keys())
            writer.writeheader()
            writer.writerows(self.records)
        return filepath

    def save_q_table(self, q_table: np.ndarray, filename: str = "q_table.npy") -> Path:
        filepath = self.output_path / filename
        # Preserva a matriz em formato NumPy para carregamento posterior sem
        # conversões de texto ou perda de precisão dos valores.
        np.save(filepath, q_table)
        return filepath