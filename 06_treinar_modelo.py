import argparse
import importlib
import random
import time
import json
from pathlib import Path
import platform
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

# carrega módulos locais
carregamento_module = importlib.import_module("04_carregamento_dataset")
obter_dataloaders = carregamento_module.obter_dataloaders

modelo_module = importlib.import_module("05_modelo_cnn")
CNNClassificadorGatos = modelo_module.CNNClassificadorGatos

# configura dispositivo
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def definir_seed(seed: int = 42):
    # garante reprodutibilidade
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def plotar_curvas_aprendizado(historico, melhor_epoca, caminho_salvar):
    # organiza dados dos gráficos
    epocas = range(1, len(historico["train_loss"]) + 1)

    plt.style.use(
        "seaborn-v0_8-whitegrid"
        if "seaborn-v0_8-whitegrid" in plt.style.available
        else "default"
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # apresenta evolução da perda
    ax1.plot(
        epocas,
        historico["train_loss"],
        label="Treino Loss",
        color="#1f77b4",
        linewidth=2
    )

    ax1.plot(
        epocas,
        historico["val_loss"],
        label="Validação Loss",
        color="#ff7f0e",
        linewidth=2
    )

    ax1.axvline(
        x=melhor_epoca,
        color="red",
        linestyle="--",
        alpha=0.7,
        label=f"Melhor época ({melhor_epoca})"
    )

    ax1.set_title(
        "Evolução da Perda (Cross-Entropy Loss)",
        fontsize=12,
        fontweight="bold"
    )
    ax1.set_xlabel("Épocas", fontsize=10)
    ax1.set_ylabel("Perda", fontsize=10)
    ax1.legend(loc="upper right")

    # apresenta evolução da acurácia
    ax2.plot(
        epocas,
        historico["train_acc"],
        label="Treino Acc (%)",
        color="#1f77b4",
        linewidth=2
    )

    ax2.plot(
        epocas,
        historico["val_acc"],
        label="Validação Acc (%)",
        color="#ff7f0e",
        linewidth=2
    )

    ax2.axvline(
        x=melhor_epoca,
        color="red",
        linestyle="--",
        alpha=0.7,
        label=f"Melhor época ({melhor_epoca})"
    )

    ax2.set_title(
        "Evolução da Acurácia (%)",
        fontsize=12,
        fontweight="bold"
    )
    ax2.set_xlabel("Épocas", fontsize=10)
    ax2.set_ylabel("Acurácia (%)", fontsize=10)
    ax2.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(caminho_salvar, dpi=300)
    plt.close(fig)

    print(f"gráfico salvo em: {caminho_salvar}")

def treinar(epocas: int, batch_size: int, lr: float, paciencia: int):
    # inicializa experimento
    definir_seed(42)

    # detecta dinamicamente o sistema operacional e direciona a pasta de outputs
    sistema_atual = platform.system().lower()
    pasta_outputs = Path(f"outputs/{sistema_atual}/01_cnn_scratch/runs/run_001")
    pasta_outputs.mkdir(parents=True, exist_ok=True)

    inicio_treino = time.time()

    # carrega dados e modelo
    train_loader, valid_loader, _, classes = obter_dataloaders(
        tamanho_lote=batch_size
    )

    modelo = CNNClassificadorGatos(
        num_classes=len(classes)
    ).to(device)

    criterio = nn.CrossEntropyLoss()

    # configura otimizador
    otimizador = optim.Adam(
        modelo.parameters(),
        lr=lr,
        weight_decay=1e-4
    )

    # configura agendador
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        otimizador,
        mode="min",
        factor=0.5,
        patience=2
    )

    melhor_perda_val = float("inf")
    melhor_epoca = 0
    paciencia_contador = 0

    caminho_salvar_modelo = pasta_outputs / "melhor_modelo.pt"

    historico = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": []
    }

    # apresenta configurações
    print("\n" + "=" * 50)
    print(f"TREINAMENTO DA CNN ({sistema_atual.upper()})")
    print("=" * 50)
    print(f"dispositivo: {device}")
    print(f"épocas: {epocas} | batch: {batch_size} | lr: {lr}")
    print(f"paciência: {paciencia}")

    epoca_finalizada = 0

    for epoca in range(epocas):
        epoca_finalizada = epoca

        # executa treinamento
        modelo.train()

        perda_treino_acumulada = 0.0
        corretas_treino = 0
        total_treino = 0

        for imagens, rotulos in train_loader:
            imagens = imagens.to(device)
            rotulos = rotulos.to(device)

            otimizador.zero_grad()

            saidas = modelo(imagens)
            perda = criterio(saidas, rotulos)

            perda.backward()
            otimizador.step()

            perda_treino_acumulada += perda.item() * imagens.size(0)

            _, predicoes = torch.max(saidas, 1)

            corretas_treino += (
                predicoes == rotulos
            ).sum().item()

            total_treino += rotulos.size(0)

        perda_treino = perda_treino_acumulada / total_treino
        acuracia_treino = (corretas_treino / total_treino) * 100

        # executa validação
        modelo.eval()

        perda_valid_acumulada = 0.0
        corretas_valid = 0
        total_valid = 0

        with torch.no_grad():
            for imagens, rotulos in valid_loader:
                imagens = imagens.to(device)
                rotulos = rotulos.to(device)

                saidas = modelo(imagens)
                perda = criterio(saidas, rotulos)

                perda_valid_acumulada += perda.item() * imagens.size(0)

                _, predicoes = torch.max(saidas, 1)

                corretas_valid += (
                    predicoes == rotulos
                ).sum().item()

                total_valid += rotulos.size(0)

        perda_valid = perda_valid_acumulada / total_valid
        acuracia_valid = (corretas_valid / total_valid) * 100

        # atualiza agendador
        scheduler.step(perda_valid)

        # registra métricas
        historico["train_loss"].append(perda_treino)
        historico["val_loss"].append(perda_valid)
        historico["train_acc"].append(acuracia_treino)
        historico["val_acc"].append(acuracia_valid)

        # apresenta resultados
        print(f"\népoca {epoca + 1}/{epocas}")
        print("-" * 40)

        print(
            f"[TRAIN] Loss: {perda_treino:.4f} | "
            f"Acurácia: {acuracia_treino:.2f}%"
        )

        print(
            f"[VAL]   Loss: {perda_valid:.4f} | "
            f"Acurácia: {acuracia_valid:.2f}%"
        )

        # atualiza melhor checkpoint
        if perda_valid < melhor_perda_val:
            melhor_perda_val = perda_valid
            melhor_epoca = epoca + 1
            paciencia_contador = 0

            torch.save(
                modelo.state_dict(),
                caminho_salvar_modelo
            )

            print(
                f"novo melhor modelo: "
                f"{melhor_perda_val:.4f}"
            )

        else:
            paciencia_contador += 1

            print(
                f"sem melhoria na validação: "
                f"{paciencia_contador}/{paciencia}"
            )

        # interrompe sem melhorias
        if paciencia_contador >= paciencia:
            print(
                f"\nearly stopping: "
                f"treinamento interrompido na época {epoca + 1}"
            )
            break

    # calcula duração
    tempo_total = time.time() - inicio_treino
    total_epocas_rodadas = epoca_finalizada + 1

    tempo_medio_epoca = (
        tempo_total / total_epocas_rodadas
        if total_epocas_rodadas > 0
        else 0
    )

    # MELHORIA: Captura a melhor acurácia de validação alcançada durante o treino
    melhor_acc_validacao = max(historico["val_acc"]) if historico["val_acc"] else 0.0

    relatorio_tempo = {
        "tempo_total_segundos": round(tempo_total, 2),
        "tempo_total_minutos": round(tempo_total / 60, 2),
        "tempo_medio_por_epoca_segundos": round(
            tempo_medio_epoca, 2
        ),
        "epocas_executadas": total_epocas_rodadas,
        "melhor_acuracia_validacao_pct": round(melhor_acc_validacao, 2)  # <-- Adicionado para uniformizar com os blocos 09 e 10
    }

    # salva relatório de tempo
    caminho_tempo = pasta_outputs / "06_tempo_treino.json"

    with open(caminho_tempo, "w", encoding="utf-8") as arquivo:
        json.dump(
            relatorio_tempo,
            arquivo,
            indent=4,
            ensure_ascii=False
        )

    # salva histórico
    torch.save(
        historico,
        pasta_outputs / "historico_treino.pt"
    )

    # gera gráficos
    caminho_grafico = pasta_outputs / "06_curvas_treinamento.png"

    plotar_curvas_aprendizado(
        historico,
        melhor_epoca,
        caminho_grafico
    )

    # apresenta resumo final
    print("\n" + "=" * 50)
    print("TREINAMENTO CONCLUÍDO")
    print("=" * 50)

    print(
        f"tempo total: "
        f"{tempo_total // 60:.0f}m {tempo_total % 60:.0f}s"
    )

    print(f"tempo médio por época: {tempo_medio_epoca:.2f}s")

    print(
        f"melhor perda de validação: "
        f"{melhor_perda_val:.4f} (época {melhor_epoca})"
    )

    print(f"modelo salvo em: {caminho_salvar_modelo}")
    print(f"relatório salvo em: {caminho_tempo}")
    print(f"gráfico salvo em: {caminho_grafico}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="treinamento da cnn para classificação de felinos"
    )

    parser.add_argument(
        "--epocas",
        type=int,
        default=20,
        help="número máximo de épocas"
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="tamanho do lote de imagens"
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=0.001,
        help="taxa de aprendizado inicial"
    )

    parser.add_argument(
        "--paciencia",
        type=int,
        default=3,
        help="épocas sem melhoria para early stopping"
    )

    args = parser.parse_args()

    treinar(
        epocas=args.epocas,
        batch_size=args.batch_size,
        lr=args.lr,
        paciencia=args.paciencia
    )