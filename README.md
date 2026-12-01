
# Classificação de Felinos Silvestres — Pipeline Experimental & Inferência (PyTorch)

Pipeline completo de Visão Computacional e Pesquisa & Desenvolvimento (P&D) para classificação multiclasse de **10 espécies de felinos silvestres** (*Cats in the Wild*), estruturado com rastreabilidade de métricas, monitoramento de hardware e benchmark comparativo entre **Windows** e **Linux**.

## Resultados e Modelo Selecionado

A experimentação avaliou três estratégias progressivas de modelagem sobre imagens redimensionadas para `128x128` (`RGB`, normalização ImageNet):

1. **CNN Customizada (Treinamento do Zero)** — *baseline* arquitetural (`05_modelo_cnn.py`).
2. **MobileNetV2 (Transfer Learning)** — extrator de características congelado (`09_transfer_learning_mobilenet.py`).
3. **MobileNetV2 (Fine-Tuning)** — modelo vencedor selecionado para produção e inferência (`10_fine_tuning_mobilenet.py`), atingindo **94,96% de acurácia** em ambiente Windows.

## Relatórios Técnicos — GitHub Pages

Os resultados experimentais e artefatos visuais, incluindo matrizes de confusão, curvas de aprendizado, comparações de desempenho e diagnósticos de hardware, estão disponíveis no portal:

**[Acessar Portal Consolidado de Resultados](https://dsci-apprentice.github.io/projeto-cnn-gatitos/)**

## Estrutura do Repositório

```text
projeto-cnn-gatitos/
├── 01_explorar_dataset.py             # Inspeção do dataset bruto (KaggleHub) e caracterização visual
├── 02_redividir_dados.py              # Particionamento estratificado (train / val / test)
├── 03_data_augmentation.py            # Políticas de aumento de dados e pré-processamento
├── 04_carregamento_dataset.py         # DataLoaders e pipeline de tensores PyTorch
├── 05_modelo_cnn.py                   # Arquitetura CNN baseline treinada do zero
├── 06_treinar_modelo.py               # Loop de treinamento, checkpoints e registro de tempo
├── 07_avaliar_modelo.py               # Avaliação estatística, matriz de confusão e métricas por classe
├── 08_monitoramento_hardware.py       # Coleta de metadados de CPU/GPU, RAM e sistema operacional
├── 09_transfer_learning_mobilenet.py  # Experimento com MobileNetV2 (camadas congeladas)
├── 10_fine_tuning_mobilenet.py        # Experimento vencedor com MobileNetV2 (ajuste fino)
├── 11_comparacao_modelos.py           # Consolidação quantitativa entre os três modelos
├── 12_teste_externo_cnn.py            # Validação de generalização em conjunto externo
├── app_streamlit.py                   # Interface interativa de inferência em CPU (MobileNetV2 Fine-Tuning)
├── index.html                         # Página índice publicada no GitHub Pages
├── outputs/                           # Checkpoints (.pth), gráficos e arquivos JSON por sistema operacional
├── relatorios/                        # Relatórios técnicos consolidados (HTML e JSON)
└── requirements.txt                   # Dependências do ambiente
```

## Configuração do Ambiente

O projeto foi validado com **Python 3.12**, com suporte à execução em GPU ou CPU.

### Windows (PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Linux (Bash)

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Bancada Interativa de Inferência — Streamlit

A interface `app_streamlit.py` permite realizar classificações de imagens utilizando exclusivamente o modelo **MobileNetV2 (Fine-Tuning)**, com inferência em CPU.

### Funcionalidades

- **Upload de imagens:** envio de imagens pelo navegador para classificação.
- **Detecção dinâmica de classes:** identificação automática das classes a partir das subpastas ordenadas do diretório de treinamento (`dados_reorganizados/train`) ou do cache local do KaggleHub, com alternativa de contingência para as dez espécies.
- **Diagnóstico de P&D:** apresentação da acurácia de referência do experimento, confiança Top-1, margem entre Top-1 e Top-2, ranking Top-3 e distribuição completa de probabilidades.
- **Inferência em CPU:** execução sem necessidade de GPU.

### Classes reconhecidas

1. AFRICAN LEOPARD
2. CARACAL
3. CHEETAH
4. CLOUDED LEOPARD
5. JAGUAR
6. LIONS
7. OCELOT
8. PUMA
9. SNOW LEOPARD
10. TIGER

### Execução local

Com o ambiente virtual ativado, execute:

```bash
streamlit run app_streamlit.py
```

A aplicação será disponibilizada localmente pelo Streamlit, com acesso pelo navegador.