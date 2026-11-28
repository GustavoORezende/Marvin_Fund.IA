from config.hyperparameters import ExperimentConfig
from src.ambiente import TrashGridEnv
from src.agent import QLearningAgent
from src.logger import ExperimentLogger
from src.trainer import QLearningTrainer

def main():
    # Centraliza os parâmetros do experimento para manter a configuração do
    # ambiente, do agente e da duração do treinamento consistente.
    cfg = ExperimentConfig()

    # Cria o ambiente com tamanho, densidades de conteúdo e horizonte definidos
    # na configuração; a semente controla sua aleatoriedade.
    env = TrashGridEnv(cfg)

    # Inicializa o agente Q-Learning com as dimensões do problema e os
    # parâmetros que controlam aprendizado, desconto e exploração.
    agent = QLearningAgent(cfg)

    # O logger reúne as métricas por episódio e salva os resultados na pasta
    # configurada; o trainer coordena as interações entre agente e ambiente.
    logger = ExperimentLogger(output_dir="results")
    trainer = QLearningTrainer(
        env=env,
        agent=agent,
        logger=logger,
        num_episodes=cfg.K,
    )

    # Executa todos os episódios de treinamento antes de persistir os resultados.
    print("Iniciando treinamento do Marvin...")
    trainer.train()

    # Salva as métricas em CSV e a tabela Q em formato NumPy para análise ou
    # reutilização posterior; os caminhos retornados são exibidos ao final.
    csv_path = logger.save_csv()
    q_path = logger.save_q_table(agent.q_table)
    print(f"Concluído. Métricas salvas em: {csv_path} | Q-table em: {q_path}")


# Permite importar este módulo sem iniciar o treinamento automaticamente.
if __name__ == "__main__":
    main()