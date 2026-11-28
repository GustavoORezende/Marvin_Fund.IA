import pandas as pd
import matplotlib.pyplot as plt

def plot_training_results(csv_path: str = "results/training_metrics.csv") -> None:
    # Lê uma linha de métricas por episódio, gerada pelo logger durante o treino.
    df = pd.read_csv(csv_path)
    # Suaviza oscilações entre episódios sem remover a curva bruta de recompensa.
    window = 50  # Média móvel para suavizar o ruído estocástico

    # Compartilha o eixo x para facilitar a comparação da evolução das métricas.
    fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True)

    # 1. Recompensa acumulada por episódio
    # A série transparente mostra a variação individual; a média móvel destaca a tendência.
    axes[0].plot(df["episode"], df["total_reward"], alpha=0.25, color="steelblue", label="Por episódio")
    axes[0].plot(df["episode"], df["total_reward"].rolling(window).mean(), color="navy", label=f"Média móvel ({window})")
    axes[0].set_ylabel("Recompensa Total")
    axes[0].set_title("Curva de Aprendizado - Marvin (Q-Learning Tabular)")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.5)

    # 2. Taxa de coleta (%)
    # A média móvel facilita observar se o agente melhora na coleta ao longo do treino.
    axes[1].plot(df["episode"], df["collection_rate_pct"].rolling(window).mean(), color="forestgreen")
    axes[1].set_ylabel("Lixo Coletado (%)")
    axes[1].grid(True, linestyle="--", alpha=0.5)

    # 3. Colisões com paredes por episódio
    # Uma tendência descendente pode indicar que o agente está aprendendo a evitar obstáculos.
    axes[2].plot(df["episode"], df["collisions"].rolling(window).mean(), color="crimson")
    axes[2].set_ylabel("Colisões / Episódio")
    axes[2].set_xlabel("Episódio")
    axes[2].grid(True, linestyle="--", alpha=0.5)

    # Ajusta espaçamentos, exporta a figura em alta resolução e abre a janela do gráfico.
    plt.tight_layout()
    plt.savefig("results/learning_curves.png", dpi=300)
    plt.show()

if __name__ == "__main__":
    plot_training_results()