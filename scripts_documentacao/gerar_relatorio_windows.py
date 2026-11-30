import argparse
import base64
import json
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_REL = "relatorios/windows/relatorio_windows.html"

JSON_PATHS = {
    "hardware": BASE_DIR / "outputs/windows/01_cnn_scratch/runs/run_001/08_metadados_hardware.json",
    "cnn_tempo": BASE_DIR / "outputs/windows/01_cnn_scratch/runs/run_001/06_tempo_treino.json",
    "tl": BASE_DIR / "outputs/windows/02_transfer_learning/runs/run_001/09_relatorio_transfer_learning.json",
    "ft": BASE_DIR / "outputs/windows/03_fine_tuning/runs/run_001/10_relatorio_fine_tuning.json",
    "comparativo": BASE_DIR / "relatorios/windows/comparativos/11_relatorio_comparativo_geral.json",
    "teste_externo": BASE_DIR / "outputs/windows/01_cnn_scratch/runs/run_001/12_relatorio_teste_externo_cnn.json",
}

CHART_SPECS = [
    {"key": "painel_comparativo", "cat": "comparativo", "titulo": "Painel Comparativo Geral (Validação — Windows)", "desc": "Acurácia de validação consolidada entre CNN From Scratch, Transfer Learning e Fine-Tuning.", "candidates": ["relatorios/windows/comparativos/11_painel_comparativo_geral.png", "relatorios/windows/comparativos/11_painel_comparativo_geral.jpg"]},
    {"key": "curvas_cnn", "cat": "cnn", "titulo": "CNN From Scratch — Curvas de Perda e Acurácia", "desc": "Evolução da perda (Cross-Entropy) e acurácia (%) ao longo das épocas executadas.", "candidates": ["outputs/windows/01_cnn_scratch/runs/run_001/06_curvas_treinamento.jpg", "outputs/windows/01_cnn_scratch/runs/run_001/06_curvas_treinamento.png"]},
    {"key": "taxa_erro_cnn", "cat": "cnn", "titulo": "CNN From Scratch — Evolução da Taxa de Erro (%)", "desc": "Evolução da taxa de erro (%) em treino e validação por época.", "candidates": ["outputs/windows/01_cnn_scratch/runs/run_001/07_grafico_taxa_erro.png", "outputs/windows/01_cnn_scratch/runs/run_001/07_grafico_taxa_erro.jpg"]},
    {"key": "matrizes_confusao", "cat": "cnn", "titulo": "CNN From Scratch — Matrizes de Confusão (Teste)", "desc": "Contagens absolutas e recall normalizado (%) nas 256 imagens de teste (208 acertos = 81,25%).", "candidates": ["outputs/windows/01_cnn_scratch/runs/run_001/07_matrizes_confusao.jpg", "outputs/windows/01_cnn_scratch/runs/run_001/07_matrizes_confusao.png"]},
    {"key": "metricas_classe", "cat": "cnn", "titulo": "CNN From Scratch — Métricas Detalhadas por Espécie", "desc": "Precisão, Recall e F1-Score (%) por espécie no conjunto de teste.", "candidates": ["outputs/windows/01_cnn_scratch/runs/run_001/07_metricas_por_classe.png", "outputs/windows/01_cnn_scratch/runs/run_001/07_metricas_por_classe.jpg"]},
    {"key": "teste_externo_fig", "cat": "cnn", "titulo": "CNN From Scratch — Teste Externo Padronizado", "desc": "Comparação visual de inferência entre amostras de desenvolvimento e dataset externo padronizado.", "candidates": ["outputs/windows/01_cnn_scratch/runs/run_001/12_comparacao_comportamento_cnn.jpg", "outputs/windows/01_cnn_scratch/runs/run_001/12_comparacao_comportamento_cnn.png"]},
    {"key": "curvas_tl", "cat": "mobilenet", "titulo": "MobileNetV2 (Transfer Learning) — Curvas de Aprendizado", "desc": "Backbone congelado por 10 épocas; evolução da perda e da acurácia de validação.", "candidates": ["outputs/windows/02_transfer_learning/runs/run_001/09_curvas_transfer_learning.png", "outputs/windows/02_transfer_learning/runs/run_001/09_curvas_transfer_learning.jpg"]},
    {"key": "curvas_ft", "cat": "mobilenet", "titulo": "MobileNetV2 (Fine-Tuning) — Curvas de Aprendizado", "desc": "Descongelamento de features[14:] por 10 épocas; evolução da perda e da acurácia de validação.", "candidates": ["outputs/windows/03_fine_tuning/runs/run_001/10_curvas_fine_tuning.png", "outputs/windows/03_fine_tuning/runs/run_001/10_curvas_fine_tuning.jpg"]},
    {"key": "dataset_char", "cat": "dataset", "titulo": "Caracterização Visual do Dataset (Train)", "desc": "Amostra representativa de cada uma das 10 classes de felinos no conjunto de treino.", "candidates": ["outputs/windows/01_cnn_scratch/runs/run_001/01_caracterizacao_visual_dataset.jpg", "outputs/windows/01_cnn_scratch/runs/run_001/01_caracterizacao_visual_dataset.png"]},
    {"key": "aug_demo", "cat": "dataset", "titulo": "Demonstração das Transformações de Data Augmentation", "desc": "Comparação entre imagem original, flip horizontal, rotação (15°), color jitter, crop e translação afim.", "candidates": ["outputs/windows/01_cnn_scratch/runs/run_001/03_demonstracao_transformacoes.jpg", "outputs/windows/01_cnn_scratch/runs/run_001/03_demonstracao_transformacoes.png"]},
]

ESPECIES_TESTE_CNN = [
    {"especie": "TIGER", "suporte": 26, "acertos": 25, "precisao": 96.2, "recall": 96.2, "f1": 96.2, "confusao": "1 → CARACAL (3,8%)"},
    {"especie": "SNOW LEOPARD", "suporte": 24, "acertos": 21, "precisao": 95.5, "recall": 87.5, "f1": 91.3, "confusao": "2 → CHEETAH (8,3%), 1 → CLOUDED LEOPARD"},
    {"especie": "OCELOT", "suporte": 25, "acertos": 25, "precisao": 75.8, "recall": 100.0, "f1": 86.2, "confusao": "0 falsos negativos (recebeu 6 de CLOUDED LEOPARD)"},
    {"especie": "LIONS", "suporte": 25, "acertos": 21, "precisao": 87.5, "recall": 84.0, "f1": 85.7, "confusao": "4 → PUMA (16,0%)"},
    {"especie": "CHEETAH", "suporte": 25, "acertos": 19, "precisao": 90.5, "recall": 76.0, "f1": 82.6, "confusao": "3 → JAGUAR (12,0%), 1 → AFRICAN LEOPARD/LIONS/TIGER"},
    {"especie": "CARACAL", "suporte": 26, "acertos": 20, "precisao": 87.0, "recall": 76.9, "f1": 81.6, "confusao": "5 → PUMA (19,2%), 1 → LIONS (3,8%)"},
    {"especie": "CLOUDED LEOPARD", "suporte": 25, "acertos": 18, "precisao": 90.0, "recall": 72.0, "f1": 80.0, "confusao": "6 → OCELOT (24,0%), 1 → SNOW LEOPARD (4,0%)"},
    {"especie": "AFRICAN LEOPARD", "suporte": 26, "acertos": 20, "precisao": 80.0, "recall": 76.9, "f1": 78.4, "confusao": "6 → JAGUAR (23,1%)"},
    {"especie": "PUMA", "suporte": 26, "acertos": 22, "precisao": 68.8, "recall": 84.6, "f1": 75.9, "confusao": "2 → CARACAL (7,7%), 1 → CLOUDED LEOPARD/LIONS"},
    {"especie": "JAGUAR", "suporte": 26, "acertos": 19, "precisao": 67.9, "recall": 73.1, "f1": 70.4, "confusao": "4 → AFRICAN LEOPARD (15,4%), 2 → OCELOT, 1 → PUMA"},
]


def fmt_ptbr(valor: float, decimais: int = 2, sinal: bool = False) -> str:
    num = float(valor)
    prefixo = "+" if (sinal and num > 0) else ("-" if num < 0 else "")
    abs_val = abs(num)
    formatado = f"{abs_val:,.{decimais}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"{prefixo}{formatado}"


def caminho_relativo_html(base_dir: Path, destino_html: Path, alvo_rel: str) -> str:
    alvo_abs = (base_dir / alvo_rel).resolve()
    pasta_html = destino_html.parent.resolve()
    return Path(os.path.relpath(alvo_abs, start=pasta_html)).as_posix()


def carregar_jsons(base_dir: Path) -> dict:
    dados = {}
    for chave, caminho in JSON_PATHS.items():
        if not caminho.exists():
            raise FileNotFoundError(f"Arquivo JSON obrigatório não encontrado: {caminho}")
        with open(caminho, "r", encoding="utf-8") as f:
            dados[chave] = json.load(f)
    return dados


def resolver_graficos(base_dir: Path, destino_html: Path, embutir_base64: bool = True) -> list:
    graficos = []
    for spec in CHART_SPECS:
        encontrado = next(((base_dir / rel) for rel in spec["candidates"] if (base_dir / rel).exists()), None)
        caminhos_rel = [caminho_relativo_html(base_dir, destino_html, rel) for rel in spec["candidates"]]
        if encontrado is not None and embutir_base64:
            mime = "image/png" if encontrado.suffix.lower() == ".png" else "image/jpeg"
            b64 = base64.b64encode(encontrado.read_bytes()).decode("ascii")
            graficos.append({"key": spec["key"], "cat": spec["cat"], "titulo": spec["titulo"], "desc": spec["desc"], "src": f"data:{mime};base64,{b64}", "fallback": caminhos_rel[0], "embutido": True, "caminhoOrigem": encontrado.relative_to(base_dir).as_posix()})
        elif encontrado is not None:
            rel_ok = encontrado.relative_to(base_dir).as_posix()
            graficos.append({"key": spec["key"], "cat": spec["cat"], "titulo": spec["titulo"], "desc": spec["desc"], "src": caminho_relativo_html(base_dir, destino_html, rel_ok), "fallback": caminhos_rel[1] if len(caminhos_rel) > 1 else caminhos_rel[0], "embutido": False, "caminhoOrigem": rel_ok})
        else:
            graficos.append({"key": spec["key"], "cat": spec["cat"], "titulo": spec["titulo"], "desc": spec["desc"], "src": caminhos_rel[0], "fallback": caminhos_rel[1] if len(caminhos_rel) > 1 else caminhos_rel[0], "embutido": False, "caminhoOrigem": spec["candidates"][0]})
    return graficos


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Relatório Técnico — Ambiente Windows | projeto-cnn-gatitos</title>
  <style>
    :root {
      --bg: #f4f6f9;
      --surface: #ffffff;
      --surface-alt: #f8fafc;
      --primary: #162e4d;
      --primary-light: #2e6b9e;
      --accent: #0f766e;
      --warn: #b45309;
      --danger: #b91c1c;
      --text: #1f2937;
      --text-muted: #4b5563;
      --border: #d1d9e4;
      --shadow: 0 2px 8px rgba(22, 46, 77, 0.06);
      --radius: 8px;
      --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Oxygen, Ubuntu, Cantarell, sans-serif;
      --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }
    html { scroll-behavior: smooth; }
    body {
      font-family: var(--font-sans);
      background: var(--bg);
      color: var(--text);
      line-height: 1.55;
      font-size: 15px;
    }

    header.topbar {
      background: var(--primary);
      color: #fff;
      padding: 1.5rem 2rem;
      border-bottom: 4px solid var(--primary-light);
    }
    .topbar-inner {
      max-width: 1280px;
      margin: 0 auto;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-end;
      gap: 1rem;
    }
    .eyebrow {
      text-transform: uppercase;
      letter-spacing: 0.08em;
      font-size: 0.75rem;
      color: #93c5fd;
      font-weight: 700;
    }
    header.topbar h1 {
      font-size: 1.65rem;
      font-weight: 700;
      margin-top: 0.2rem;
    }
    .subtitle {
      color: #cbd5e1;
      font-size: 0.92rem;
      margin-top: 0.25rem;
    }
    .env-badge {
      background: rgba(255,255,255,0.12);
      border: 1px solid rgba(255,255,255,0.24);
      padding: 0.45rem 0.85rem;
      border-radius: 6px;
      font-size: 0.82rem;
      font-family: var(--font-mono);
    }

    nav.section-nav {
      position: sticky;
      top: 0;
      z-index: 50;
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      box-shadow: 0 1px 4px rgba(0,0,0,0.04);
    }
    .nav-inner {
      max-width: 1280px;
      margin: 0 auto;
      padding: 0 2rem;
      display: flex;
      gap: 0.5rem;
      overflow-x: auto;
    }
    .nav-inner a {
      text-decoration: none;
      color: var(--text-muted);
      font-weight: 600;
      font-size: 0.9rem;
      padding: 0.85rem 1.1rem;
      border-bottom: 3px solid transparent;
      white-space: nowrap;
      transition: all 0.15s ease;
    }
    .nav-inner a:hover, .nav-inner a.active {
      color: var(--primary);
      border-bottom-color: var(--primary-light);
    }

    main.container {
      max-width: 1280px;
      margin: 1.75rem auto 3rem;
      padding: 0 2rem;
      display: flex;
      flex-direction: column;
      gap: 2rem;
    }

    section.block {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
      padding: 1.75rem 2rem;
      scroll-margin-top: 3.75rem;
    }
    .block-header {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      flex-wrap: wrap;
      gap: 0.5rem;
      border-bottom: 2px solid var(--bg);
      padding-bottom: 0.75rem;
      margin-bottom: 1.25rem;
    }
    .block-tag {
      font-family: var(--font-mono);
      font-size: 0.78rem;
      font-weight: 700;
      color: var(--primary-light);
      background: #eff6ff;
      padding: 0.2rem 0.55rem;
      border-radius: 4px;
    }
    h2 { font-size: 1.35rem; color: var(--primary); }
    h3 { font-size: 1.05rem; color: var(--primary); margin: 1.35rem 0 0.65rem; }
    p { margin-bottom: 0.8rem; color: var(--text); }

    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 1rem;
      margin: 1rem 0 1.5rem;
    }
    .kpi-card {
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-left: 4px solid var(--primary-light);
      border-radius: 6px;
      padding: 1rem 1.1rem;
    }
    .kpi-card.highlight { border-left-color: var(--accent); }
    .kpi-label {
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--text-muted);
      font-weight: 700;
    }
    .kpi-value {
      font-size: 1.65rem;
      font-weight: 700;
      color: var(--primary);
      margin: 0.25rem 0;
      font-variant-numeric: tabular-nums;
    }
    .kpi-detail { font-size: 0.82rem; color: var(--text-muted); }

    .grid-2 {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
      gap: 1.25rem;
      margin-top: 0.75rem;
    }
    .card {
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 1.15rem 1.25rem;
    }
    .card h4 { color: var(--primary); font-size: 0.96rem; margin-bottom: 0.55rem; }
    ul.clean-list {
      padding-left: 1.2rem;
      display: flex;
      flex-direction: column;
      gap: 0.4rem;
    }
    ul.clean-list li { font-size: 0.92rem; }
    code {
      font-family: var(--font-mono);
      font-size: 0.84em;
      background: #eef2f6;
      padding: 0.12rem 0.35rem;
      border-radius: 4px;
      color: #0f172a;
    }

    .analysis-stack {
      display: flex;
      flex-direction: column;
      gap: 1.15rem;
      margin-top: 0.5rem;
    }
    article.analysis-item {
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-left: 4px solid var(--primary-light);
      border-radius: 6px;
      padding: 1.15rem 1.4rem;
    }
    article.analysis-item h3 {
      margin: 0 0 0.55rem;
      font-size: 1.05rem;
      color: var(--primary);
    }
    article.analysis-item p:last-child,
    article.analysis-item ul:last-child {
      margin-bottom: 0;
    }

    .table-controls {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 0.75rem;
      margin: 0.75rem 0;
    }
    .table-controls input, .table-controls select {
      padding: 0.45rem 0.75rem;
      border: 1px solid var(--border);
      border-radius: 5px;
      font-size: 0.88rem;
      background: #fff;
    }
    .table-wrap {
      overflow-x: auto;
      border: 1px solid var(--border);
      border-radius: 6px;
      margin-bottom: 1rem;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.89rem;
      font-variant-numeric: tabular-nums;
    }
    th, td {
      padding: 0.65rem 0.85rem;
      text-align: left;
      border-bottom: 1px solid var(--border);
    }
    th {
      background: #eef2f7;
      color: var(--primary);
      font-weight: 700;
      cursor: pointer;
      user-select: none;
      white-space: nowrap;
    }
    th:hover { background: #e2e8f0; }
    tr:last-child td { border-bottom: none; }
    tr:hover td { background: #f8fafc; }
    .num { text-align: right; }

    .pill {
      display: inline-block;
      padding: 0.15rem 0.5rem;
      border-radius: 999px;
      font-size: 0.76rem;
      font-weight: 700;
    }
    .pill-ok { background: #dcfce7; color: #166534; }
    .pill-err { background: #fee2e2; color: #991b1b; }
    .pill-na { background: #fef3c7; color: #92400e; }

    .bar-chart {
      display: flex;
      flex-direction: column;
      gap: 0.85rem;
      margin: 1rem 0;
    }
    .bar-row {
      display: grid;
      grid-template-columns: 210px 1fr 85px;
      align-items: center;
      gap: 0.75rem;
    }
    .bar-label { font-weight: 600; font-size: 0.88rem; }
    .bar-track {
      background: #e5e9f0;
      height: 22px;
      border-radius: 4px;
      overflow: hidden;
    }
    .bar-fill {
      height: 100%;
      border-radius: 4px;
      transition: width 0.35s ease;
    }
    .bar-val {
      font-family: var(--font-mono);
      font-size: 0.86rem;
      font-weight: 700;
      text-align: right;
    }

    .tabs {
      display: flex;
      flex-wrap: wrap;
      gap: 0.45rem;
      margin: 0.85rem 0 0.75rem;
    }
    .tab-btn {
      background: var(--surface-alt);
      border: 1px solid var(--border);
      color: var(--text);
      padding: 0.45rem 0.85rem;
      border-radius: 5px;
      font-size: 0.84rem;
      font-weight: 600;
      cursor: pointer;
    }
    .tab-btn.active {
      background: var(--primary);
      color: #fff;
      border-color: var(--primary);
    }
    .tab-meta {
      font-size: 0.85rem;
      color: var(--text-muted);
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 0.6rem 0.9rem;
      margin-bottom: 1rem;
    }
    .carousel-shell {
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 1.15rem 1.25rem;
    }
    .carousel-toolbar {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 0.75rem;
      margin-bottom: 0.9rem;
    }
    .carousel-counter {
      font-family: var(--font-mono);
      font-size: 0.84rem;
      font-weight: 700;
      color: var(--primary);
      background: #eef2f7;
      padding: 0.25rem 0.65rem;
      border-radius: 999px;
    }
    .carousel-arrows {
      display: flex;
      gap: 0.5rem;
    }
    .nav-arrow {
      background: #fff;
      border: 1px solid var(--border);
      color: var(--primary);
      padding: 0.42rem 0.85rem;
      border-radius: 5px;
      font-size: 0.85rem;
      font-weight: 700;
      cursor: pointer;
      transition: all 0.15s ease;
    }
    .nav-arrow:hover:not(:disabled) {
      background: var(--primary);
      color: #fff;
      border-color: var(--primary);
    }
    .nav-arrow:disabled {
      opacity: 0.42;
      cursor: not-allowed;
    }
    figure.carousel-slide {
      margin: 0;
      display: flex;
      flex-direction: column;
      gap: 0.7rem;
    }
    .img-frame {
      background: #fff;
      border: 1px solid #e2e8f0;
      border-radius: 6px;
      padding: 0.75rem;
      text-align: center;
      min-height: 280px;
      max-height: 540px;
      display: flex;
      align-items: center;
      justify-content: center;
      overflow: hidden;
    }
    .img-frame img {
      max-width: 100%;
      max-height: 510px;
      width: auto;
      height: auto;
      object-fit: contain;
      border-radius: 4px;
      cursor: zoom-in;
    }
    .carousel-dots {
      display: flex;
      flex-wrap: wrap;
      gap: 0.4rem;
      margin-top: 0.85rem;
      padding-top: 0.75rem;
      border-top: 1px solid var(--border);
    }
    .carousel-dot {
      background: #fff;
      border: 1px solid var(--border);
      color: var(--text-muted);
      font-family: var(--font-mono);
      font-size: 0.78rem;
      font-weight: 700;
      min-width: 30px;
      height: 30px;
      border-radius: 5px;
      cursor: pointer;
    }
    .carousel-dot.active {
      background: var(--primary-light);
      color: #fff;
      border-color: var(--primary-light);
    }
    .img-fallback {
      font-size: 0.83rem;
      color: var(--text-muted);
      padding: 1.25rem;
    }
    figcaption { font-size: 0.84rem; color: var(--text-muted); }
    figcaption strong { color: var(--primary); display: block; margin-bottom: 0.15rem; }

    .callout {
      border-left: 4px solid var(--primary-light);
      background: #f0f7ff;
      padding: 0.95rem 1.15rem;
      border-radius: 0 6px 6px 0;
      margin: 0.9rem 0;
      font-size: 0.92rem;
    }
    .callout.warn {
      border-left-color: var(--warn);
      background: #fffbeb;
    }

    footer.doc-footer {
      max-width: 1280px;
      margin: 0 auto 2.5rem;
      padding: 0 2rem;
      font-size: 0.82rem;
      color: var(--text-muted);
      display: flex;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 0.5rem;
    }

    .modal {
      display: none;
      position: fixed;
      inset: 0;
      background: rgba(15, 23, 42, 0.85);
      z-index: 100;
      padding: 2rem;
      align-items: center;
      justify-content: center;
    }
    .modal.open { display: flex; }
    .modal img {
      max-width: 95vw;
      max-height: 90vh;
      background: #fff;
      padding: 0.5rem;
      border-radius: 6px;
    }

    .overview-split {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
      gap: 1.25rem;
      margin: 0.75rem 0 0.25rem;
    }
    .overview-panel {
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 1.1rem 1.25rem;
    }
    .overview-panel h3 {
      margin: 0 0 0.75rem;
      font-size: 1rem;
    }
    .spec-list {
      display: flex;
      flex-direction: column;
      gap: 0.55rem;
    }
    .spec-row {
      display: grid;
      grid-template-columns: 145px 1fr;
      gap: 0.65rem;
      font-size: 0.89rem;
      padding-bottom: 0.5rem;
      border-bottom: 1px dashed #e2e8f0;
    }
    .spec-row:last-child {
      border-bottom: none;
      padding-bottom: 0;
    }
    .spec-row dt {
      font-weight: 700;
      color: var(--text-muted);
    }
    .spec-row dd {
      color: var(--text);
    }

    @media (max-width: 720px) {
      .spec-row { grid-template-columns: 1fr; gap: 0.2rem; }
      .figure-grid { grid-template-columns: 1fr; }
      .bar-row { grid-template-columns: 1fr; gap: 0.25rem; }
      .bar-val { text-align: left; }
      section.block { padding: 1.25rem; }
    }
  </style>
</head>
<body>

<header class="topbar">
  <div class="topbar-inner">
    <div>
      <div class="eyebrow">PD&I Aplicado · Residência Tecnológica · projeto-cnn-gatitos</div>
      <h1>Relatório Técnico de Experimentos — Ambiente Windows</h1>
      <p class="subtitle">Avaliação comparativa entre CNN treinada do zero, Transfer Learning e Fine-Tuning com MobileNetV2 na classificação de dez espécies de felinos</p>
    </div>
    <div class="env-badge" id="envBadge"></div>
  </div>
</header>

<nav class="section-nav" aria-label="Navegação principal">
  <div class="nav-inner">
    <a href="#visao-geral" class="active">1. Visão Geral</a>
    <a href="#resultados">2. Resultados</a>
    <a href="#analise">3. Análise</a>
    <a href="#conclusao">4. Conclusão</a>
  </div>
</nav>

<main class="container">

  <section id="visao-geral" class="block">
    <div class="block-header">
      <h2>1. Visão Geral</h2>
      <span class="block-tag">BLOCO 01 · ESCOPO E METODOLOGIA</span>
    </div>

    <p>Este documento consolida os experimentos executados no ambiente <strong>Windows</strong> para classificação supervisionada de imagens de <strong>10 espécies de felinos selvagens</strong> (<code>AFRICAN LEOPARD</code>, <code>CARACAL</code>, <code>CHEETAH</code>, <code>CLOUDED LEOPARD</code>, <code>JAGUAR</code>, <code>LIONS</code>, <code>OCELOT</code>, <code>PUMA</code>, <code>SNOW LEOPARD</code> e <code>TIGER</code>). O objetivo técnico é mensurar o ganho de acurácia, a estabilidade de convergência e o custo temporal de execução em CPU ao comparar uma rede convolucional proprietária treinada do zero com estratégias de transferência de aprendizado baseadas em <code>MobileNetV2</code>.</p>

    <div class="overview-split">
      <div class="overview-panel">
        <h3>Pipeline de Dados e Reprodutibilidade</h3>
        <dl class="spec-list">
          <div class="spec-row">
            <dt>Base principal</dt>
            <dd><code>gpiosenka/cats-in-the-wild-image-classification</code> (<code>01_explorar_dataset.py</code>)</dd>
          </div>
          <div class="spec-row">
            <dt>Particionamento</dt>
            <dd>Divisão estratificada por classe em <code>80% treino / 10% validação / 10% teste</code> com <code>seed = 42</code> (<code>02_redividir_dados.py</code>)</dd>
          </div>
          <div class="spec-row">
            <dt>Balanceamento (train)</dt>
            <dd><em>Data augmentation</em> offline até <strong>1.000 imagens/classe</strong> (10.000 imagens): flip horizontal, rotação (±15°), <em>color jitter</em>, <em>random resized crop</em> e translação afim (<code>03_data_augmentation.py</code>)</dd>
          </div>
          <div class="spec-row">
            <dt>Pré-processamento</dt>
            <dd>Entrada em <code>128 × 128 px</code> com normalização ImageNet (<code>mean=[0.485, 0.456, 0.406]</code>, <code>std=[0.229, 0.224, 0.225]</code>)</dd>
          </div>
        </dl>
      </div>

      <div class="overview-panel">
        <h3>Ambiente Computacional Auditado (Windows)</h3>
        <dl class="spec-list" id="hwList"></dl>
      </div>
    </div>

    <h3>Abordagens Avaliadas</h3>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Abordagem</th>
            <th>Script</th>
            <th>Arquitetura e Estratégia de Treino</th>
            <th>Hiperparâmetros Principais</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>CNN From Scratch</strong></td>
            <td><code>05_modelo_cnn.py</code><br/><code>06_treinar_modelo.py</code></td>
            <td>3 blocos convolucionais (<code>3→16→32→64</code>, kernel 3×3, BatchNorm2d, ReLU, MaxPool2d), <code>AdaptiveAvgPool2d(4,4)</code> e classificador denso (<code>1024→128→10</code>, Dropout 0,3).</td>
            <td><code>lr = 0.001</code> (Adam, <code>weight_decay=1e-4</code>), <code>ReduceLROnPlateau</code> (fator 0,5, paciência 2), <em>early stopping</em> (paciência 3, máx. 20 épocas).</td>
          </tr>
          <tr>
            <td><strong>Transfer Learning</strong></td>
            <td><code>09_transfer_learning_mobilenet.py</code></td>
            <td>Backbone <code>MobileNetV2</code> (pesos <code>DEFAULT</code>) integralmente congelado; substituição da cabeça classificadora por <code>Dropout(0.2) + Linear(1280, 10)</code>.</td>
            <td><code>lr = 0.001</code> (Adam apenas no classificador), <code>batch_size = 32</code>, 10 épocas fixas, checkpoint por maior acurácia de validação.</td>
          </tr>
          <tr>
            <td><strong>Fine-Tuning</strong></td>
            <td><code>10_fine_tuning_mobilenet.py</code></td>
            <td>Backbone <code>MobileNetV2</code> com blocos iniciais congelados e descongelamento seletivo dos blocos finais (<code>features[14:]</code>) junto à cabeça <code>Dropout(0.2) + Linear</code>.</td>
            <td><code>lr = 0.0001</code> (Adam nos parâmetros treináveis), <code>batch_size = 32</code>, 10 épocas fixas, checkpoint por maior acurácia de validação.</td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>

  <section id="resultados" class="block">
    <div class="block-header">
      <h2>2. Resultados Experimentais</h2>
      <span class="block-tag">BLOCO 02 · MÉTRICAS, TABELAS E VISUALIZAÇÕES</span>
    </div>

    <div class="kpi-grid" id="kpiGrid"></div>

    <h3>2.1. Consolidação Geral das Três Abordagens (Validação e Tempo de Execução)</h3>
    <p>Os indicadores abaixo são carregados automaticamente de <code>06_tempo_treino.json</code>, <code>09_relatorio_transfer_learning.json</code>, <code>10_relatorio_fine_tuning.json</code> e <code>11_relatorio_comparativo_geral.json</code>.</p>

    <div class="table-wrap">
      <table id="tabelaAbordagens">
        <thead>
          <tr>
            <th>Abordagem</th>
            <th>Modelo</th>
            <th class="num">Melhor Acc Val (%)</th>
            <th class="num">Melhor Época</th>
            <th class="num">Épocas Exec.</th>
            <th class="num">Learning Rate</th>
            <th class="num">Tempo Total (s)</th>
            <th class="num">Tempo Total (min)</th>
            <th class="num">Média / Época (s)</th>
          </tr>
        </thead>
        <tbody id="tbodyAbordagens"></tbody>
      </table>
    </div>

    <div class="card">
      <h4>Comparativo Visual Dinâmico — Acurácia de Validação (%) vs. Tempo de Execução</h4>
      <div class="table-controls">
        <label for="metricSelect"><strong>Indicador exibido:</strong></label>
        <select id="metricSelect">
          <option value="acc">Melhor Acurácia de Validação (%)</option>
          <option value="tempo_total">Tempo Total de Treinamento (minutos)</option>
          <option value="tempo_epoca">Tempo Médio por Época (segundos)</option>
        </select>
      </div>
      <div class="bar-chart" id="dynamicBarChart"></div>
    </div>

    <h3>2.2. Desempenho por Espécie no Conjunto de Teste — CNN From Scratch</h3>
    <p>A avaliação detalhada no conjunto de teste (<code>dados_reorganizados/test</code>, <strong>256 imagens</strong>) foi executada por <code>07_avaliar_modelo.py</code> sobre <code>melhor_modelo.pt</code>. Os valores abaixo refletem as saídas de <code>07_matrizes_confusao</code> e <code>07_metricas_por_classe</code>.</p>

    <div class="table-controls">
      <input type="text" id="filtroEspecie" placeholder="Filtrar espécie (ex.: TIGER, JAGUAR)..." aria-label="Filtrar espécie" />
      <span style="font-size:0.83rem; color:var(--text-muted);">Clique nos cabeçalhos das colunas para ordenar</span>
    </div>

    <div class="table-wrap">
      <table id="tabelaEspecies">
        <thead>
          <tr>
            <th data-col="especie">Espécie</th>
            <th class="num" data-col="suporte">Amostras Teste (n)</th>
            <th class="num" data-col="acertos">Acertos</th>
            <th class="num" data-col="precisao">Precisão (%)</th>
            <th class="num" data-col="recall">Recall (%)</th>
            <th class="num" data-col="f1">F1-Score (%)</th>
            <th data-col="confusao">Principal Confusão Observada</th>
          </tr>
        </thead>
        <tbody id="tbodyEspecies"></tbody>
      </table>
    </div>

    <h3>2.3. Avaliação de Generalização Externa — CNN From Scratch</h3>
    <p id="descExterno"></p>

    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Origem</th>
            <th>Arquivo Avaliado</th>
            <th>Classe Real</th>
            <th>Classe Predita</th>
            <th class="num">Confiança (%)</th>
            <th>Compatibilidade</th>
            <th>Resultado</th>
          </tr>
        </thead>
        <tbody id="tbodyExterno"></tbody>
      </table>
    </div>

    <h3>2.4. Evidências Visuais Originais do Experimento</h3>
    <p>Selecione uma etapa experimental nas abas abaixo para inspecionar os gráficos correspondentes ou clique sobre qualquer figura para ampliá-la.</p>

    <div class="tabs" role="tablist">
      <button class="tab-btn active" data-cat="comparativo">Comparativo Geral (1)</button>
      <button class="tab-btn" data-cat="cnn">CNN From Scratch (5)</button>
      <button class="tab-btn" data-cat="mobilenet">MobileNetV2 TL & FT (2)</button>
      <button class="tab-btn" data-cat="dataset">Dataset & Augmentation (2)</button>
    </div>

    <div class="tab-meta" id="tabMeta"></div>
    <div class="carousel-shell" id="carouselShell">
      <div class="carousel-toolbar">
        <span class="carousel-counter" id="carouselCounter"></span>
        <div class="carousel-arrows">
          <button type="button" class="nav-arrow" id="prevSlideBtn" aria-label="Imagem anterior">← Anterior</button>
          <button type="button" class="nav-arrow" id="nextSlideBtn" aria-label="Próxima imagem">Próxima →</button>
        </div>
      </div>
      <div id="figureGrid"></div>
      <div class="carousel-dots" id="carouselDots" aria-label="Seleção direta de figura"></div>
    </div>
  </section>

  <section id="analise" class="block">
    <div class="block-header">
      <h2>3. Análise Técnica</h2>
      <span class="block-tag">BLOCO 03 · INTERPRETAÇÃO BASEADA EM EVIDÊNCIAS</span>
    </div>

    <div class="analysis-stack">
      <article class="analysis-item">
        <h3>3.1. Salto de Capacidade Representacional com MobileNetV2</h3>
        <p>A substituição da CNN rasa de 3 blocos (<code>73,95%</code> de acurácia máxima de validação) pelo backbone pré-treinado <code>MobileNetV2</code> elevou a acurácia de validação em <strong>+16,39 pontos percentuais</strong> no Transfer Learning (<code>90,34%</code>, ganho relativo de <code>+22,16%</code>) e em <strong>+21,01 pontos percentuais</strong> no Fine-Tuning (<code>94,96%</code>, ganho relativo de <code>+28,41%</code>).</p>
        <p>Esse comportamento confirma que filtros convolucionais pré-treinados em larga escala capturam texturas de pelagem, padrões de manchas e geometria facial de felinos de forma substancialmente mais discriminativa do que uma arquitetura treinada do zero com resolução <code>128 × 128</code>.</p>
      </article>

      <article class="analysis-item">
        <h3>3.2. Dinâmica de Convergência e Overfitting</h3>
        <ul class="clean-list">
          <li><strong>CNN From Scratch:</strong> A curva de treino caiu continuamente até ~16,7% de erro na época 13, enquanto a perda de validação atingiu o mínimo na <strong>época 10</strong> (<code>06_curvas_treinamento</code>) e passou a oscilar acima desse patamar, acionando o <em>early stopping</em> (paciência 3) na época 13.</li>
          <li><strong>Transfer Learning:</strong> Atingiu o pico de validação (<code>90,34%</code>) já na <strong>época 5</strong>, estabilizando próximo a 89,5% até a época 10 sem divergência acentuada entre treino e validação.</li>
          <li><strong>Fine-Tuning:</strong> O descongelamento de <code>features[14:]</code> com <code>lr = 0.0001</code> permitiu ajuste fino progressivo até a <strong>época 10</strong> (<code>94,96%</code>), mesmo com a acurácia de treino aproximando-se de 99,5% e leve elevação da perda de validação após a época 4.</li>
        </ul>
      </article>

      <article class="analysis-item">
        <h3>3.3. Custo Computacional em CPU (Windows)</h3>
        <p>Embora o <code>MobileNetV2</code> possua maior profundidade computacional que a CNN de 3 blocos, o tempo total de treinamento das três abordagens permaneceu na mesma ordem de grandeza (entre <strong>24,14 min</strong> e <strong>26,46 min</strong>):</p>
        <ul class="clean-list">
          <li>A CNN do zero teve o menor custo por época (<strong>115,93 s/época</strong>), mas exigiu 13 épocas (total <code>25,12 min</code>).</li>
          <li>O Transfer Learning consumiu <strong>144,85 s/época</strong> (+24,9% por época frente à CNN), mas concluiu em 10 épocas (<code>24,14 min</code> — menor tempo total).</li>
          <li>O Fine-Tuning consumiu <strong>158,79 s/época</strong> (derivado de <code>1.587,89 s / 10 épocas</code>, +9,6% por época sobre o TL devido à retropropagação nos blocos <code>features[14:]</code>), totalizando <code>26,46 min</code>.</li>
        </ul>
      </article>

      <article class="analysis-item">
        <h3>3.4. Padrões de Confusão por Espécie e Generalização Externa</h3>
        <p>Na matriz de confusão do conjunto de teste da CNN (<code>208/256</code> acertos = <strong>81,25%</strong> de acurácia global em teste), os erros concentram-se em espécies com morfologia ou padrão de manchas semelhante:</p>
        <ul class="clean-list">
          <li><strong>Par <code>AFRICAN LEOPARD</code> ↔ <code>JAGUAR</code>:</strong> 6 leopardos africanos (23,1%) foram classificados como <code>JAGUAR</code>, e 4 onças-pintadas (15,4%) foram classificadas como <code>AFRICAN LEOPARD</code>.</li>
          <li><strong>Par <code>CLOUDED LEOPARD</code> → <code>OCELOT</code>:</strong> 6 amostras de <code>CLOUDED LEOPARD</code> (24,0%) foram preditas como <code>OCELOT</code>, reduzindo a precisão de <code>OCELOT</code> para 75,8% apesar de seu recall de 100,0%.</li>
          <li><strong>Grupo <code>CARACAL</code> / <code>LIONS</code> / <code>PUMA</code>:</strong> Pelagens uniformes sem rosetas geraram confusões cruzadas (5 <code>CARACAL</code> e 4 <code>LIONS</code> preditos como <code>PUMA</code>).</li>
        </ul>
      </article>
    </div>

    <div class="callout warn">
      <strong>Nota de Auditoria sobre o Teste Externo (<code>cougar</code> vs. <code>PUMA</code>):</strong> No JSON <code>12_relatorio_teste_externo_cnn.json</code>, duas imagens externas rotuladas como <code>cougar</code> (<code>Image_22.jpg</code> e <code>Image_13.jpg</code>) foram preditas pelo modelo como <code>PUMA</code> (confianças de <code>92,48%</code> e <code>51,03%</code>). Como o script <code>12_teste_externo_cnn.py</code> verifica compatibilidade por igualdade literal de strings (<code>classe_real.casefold() in classes_compativeis</code>), essas duas amostras foram marcadas como <code>classes_compativeis: false</code> e excluídas do cálculo da acurácia externa (<code>2/3 = 66,67%</code>). Biologicamente, <em>cougar</em> e <em>puma</em> designam a mesma espécie (<em>Puma concolor</em>), o que indica acerto semântico nas duas amostras.
    </div>
  </section>

  <section id="conclusao" class="block">
    <div class="block-header">
      <h2>4. Conclusão e Síntese Técnica</h2>
      <span class="block-tag">BLOCO 04 · ACHADOS E DELIMITAÇÕES</span>
    </div>

    <div class="overview-split">
      <div class="overview-panel">
        <h3>Principais Descobertas Sustentadas pelos Dados</h3>
        <dl class="spec-list">
          <div class="spec-row">
            <dt>Desempenho / custo</dt>
            <dd>O <strong>MobileNetV2 com Fine-Tuning</strong> atingiu <strong>94,96%</strong> de acurácia de validação na época 10 (<strong>+21,01 p.p.</strong> vs. CNN do zero), com acréscimo de apenas <strong>1,34 min</strong> (<code>+5,36%</code>) no tempo total em CPU.</dd>
          </div>
          <div class="spec-row">
            <dt>Transfer Learning</dt>
            <dd>Com backbone congelado, entregou <strong>90,34%</strong> de acurácia de validação em <strong>24,14 min</strong> (menor tempo total), atingindo o pico logo na época 5.</dd>
          </div>
          <div class="spec-row">
            <dt>CNN do zero (3 blocos)</dt>
            <dd>Alcançou <code>73,95%</code> na validação e <code>81,25%</code> no split <code>test</code>, com confusões recorrentes entre felinos de rosetas (<code>JAGUAR</code> vs. <code>AFRICAN LEOPARD</code>) e de pelagem lisa (<code>PUMA</code> vs. <code>CARACAL</code> / <code>LIONS</code>).</dd>
          </div>
        </dl>
      </div>

      <div class="overview-panel">
        <h3>Escopo e Delimitações Metodológicas</h3>
        <dl class="spec-list">
          <div class="spec-row">
            <dt>Cobertura em <code>test</code></dt>
            <dd>A avaliação final no conjunto <code>test</code> (<code>07_avaliar_modelo.py</code>) corresponde à arquitetura CNN de referência; o comparativo entre as três abordagens baseia-se no split estratificado de validação (<code>10%</code>).</dd>
          </div>
          <div class="spec-row">
            <dt>Critério externo</dt>
            <dd>O ensaio externo (<code>12_teste_externo_cnn.py</code>) utiliza 5 amostras por origem (<code>seed = 42</code>) e valida compatibilidade por igualdade literal de strings, sem equivalência taxonômica entre <code>cougar</code> e <code>PUMA</code>.</dd>
          </div>
          <div class="spec-row">
            <dt>Recorte operacional</dt>
            <dd>Todos os tempos e métricas auditados neste documento refletem exclusivamente a execução em CPU no ambiente <strong>Windows</strong> (<code>8 CPUs lógicas</code>, PyTorch <code>2.15.0+cpu</code>).</dd>
          </div>
        </dl>
      </div>
    </div>

    <div class="callout">
      <strong>Regeneração Reprodutível:</strong> Este documento foi gerado automaticamente por <code>scripts_documentacao/gerar_relatorio_windows.py</code> a partir dos JSONs e evidências visuais originais de <code>outputs/windows/</code> e <code>relatorios/windows/</code>. Para atualizar o HTML após novos experimentos Windows, execute <code>python scripts_documentacao/gerar_relatorio_windows.py</code> na raiz do projeto.
    </div>
  </section>

</main>

<footer class="doc-footer">
  <span>projeto-cnn-gatitos · Relatório Técnico Windows (Gerado automaticamente a partir dos dados originais)</span>
  <span>Fontes: <code>outputs/windows/</code> e <code>relatorios/windows/</code></span>
</footer>

<div class="modal" id="imgModal" role="dialog" aria-modal="true" aria-label="Visualização ampliada">
  <img id="modalImg" src="" alt="Gráfico ampliado" />
</div>

<script>
  const DATA = /*__REPORT_DATA_JSON__*/;

  const CAT_DESCRIPTIONS = {
    comparativo: "Etapa consolidada: visão comparativa da acurácia de validação entre as três arquiteturas avaliadas no ambiente Windows.",
    cnn: "Etapa CNN From Scratch: evolução de perda, taxa de erro, matrizes de confusão, métricas por espécie e teste externo padronizado.",
    mobilenet: "Etapa MobileNetV2: curvas de treino e validação para Transfer Learning (backbone congelado) e Fine-Tuning (features[14:]).",
    dataset: "Etapa de Dados: caracterização visual das 10 classes e demonstração das transformações aplicadas no data augmentation."
  };

  let activeCat = "comparativo";
  let slideIndex = 0;

  function getFilteredCharts(cat) {
    return DATA.graficos.filter(g => g.cat === cat);
  }

  function renderCarouselSlide() {
    const items = getFilteredCharts(activeCat);
    const grid = document.getElementById("figureGrid");
    const counter = document.getElementById("carouselCounter");
    const prevBtn = document.getElementById("prevSlideBtn");
    const nextBtn = document.getElementById("nextSlideBtn");
    const dotsEl = document.getElementById("carouselDots");
    const desc = CAT_DESCRIPTIONS[activeCat] || "";

    if (!items.length) {
      grid.innerHTML = `<div class="img-fallback">Nenhuma figura nesta categoria.</div>`;
      counter.textContent = "0 / 0";
      prevBtn.disabled = true;
      nextBtn.disabled = true;
      dotsEl.innerHTML = "";
      document.getElementById("tabMeta").innerHTML = `<strong>Categoria sem figuras:</strong> ${desc}`;
      return;
    }

    if (slideIndex < 0) slideIndex = 0;
    if (slideIndex >= items.length) slideIndex = items.length - 1;

    const g = items[slideIndex];
    counter.textContent = `Figura ${slideIndex + 1} de ${items.length}`;
    prevBtn.disabled = slideIndex === 0;
    nextBtn.disabled = slideIndex === items.length - 1;

    document.getElementById("tabMeta").innerHTML =
      `<strong>${items.length} ${items.length === 1 ? "figura na etapa" : "figuras na etapa"}:</strong> ${desc}`;

    grid.innerHTML = `
      <figure class="carousel-slide">
        <div class="img-frame">
          <img
            src="${g.src}"
            data-fallback="${g.fallback}"
            data-origin="${g.caminhoOrigem}"
            alt="${g.titulo}"
            loading="lazy"
            onerror="handleImgError(this)"
            onclick="openModal(this.src)"
          />
        </div>
        <figcaption>
          <strong>${g.titulo}</strong>
          ${g.desc}
        </figcaption>
      </figure>
    `;

    dotsEl.innerHTML = items.map((item, idx) => `
      <button
        type="button"
        class="carousel-dot ${idx === slideIndex ? "active" : ""}"
        data-slide="${idx}"
        title="${item.titulo}"
        aria-label="Ir para figura ${idx + 1}: ${item.titulo}"
      >${idx + 1}</button>
    `).join("");

    dotsEl.querySelectorAll(".carousel-dot").forEach(btn => {
      btn.addEventListener("click", () => {
        slideIndex = Number(btn.getAttribute("data-slide"));
        renderCarouselSlide();
      });
    });
  }

  function applyCategoryFilter(cat) {
    activeCat = cat;
    slideIndex = 0;
    renderCarouselSlide();
  }

  function formatPtBr(val, decimals = 2, signed = false) {
    const num = Number(val);
    if (!Number.isFinite(num)) return "N/D";
    const prefix = signed && num > 0 ? "+" : "";
    const absStr = Math.abs(num).toLocaleString("pt-BR", {
      minimumFractionDigits: decimals,
      maximumFractionDigits: decimals
    });
    return `${num < 0 ? "-" : prefix}${absStr}`;
  }

  function renderHardware() {
    const hw = DATA.hardware;
    const gpuTxt = hw.cuda_disponivel ? `${hw.gpu_nome} (CUDA ativo)` : `${hw.gpu_nome} (cuda_disponivel = false)`;
    document.getElementById("envBadge").textContent =
      `${hw.sistema_operacional} ${hw.versao_so} · CPU (${hw.cpus_disponiveis} núcleos) · PyTorch ${hw.versao_pytorch}`;

    document.getElementById("hwList").innerHTML = `
      <div class="spec-row"><dt>Sistema Operacional</dt><dd>${hw.sistema_operacional} ${hw.versao_so} (<code>${hw.arquitetura}</code>)</dd></div>
      <div class="spec-row"><dt>Processador</dt><dd><code>${hw.processador}</code> (${formatPtBr(hw.cpus_disponiveis, 0)} CPUs lógicas)</dd></div>
      <div class="spec-row"><dt>Framework</dt><dd>PyTorch <code>${hw.versao_pytorch}</code> · ${gpuTxt}</dd></div>
      <div class="spec-row"><dt>DataLoader</dt><dd><code>batch_size = 32</code>, <code>num_workers = 0</code> (<code>04_carregamento_dataset.py</code>)</dd></div>
      <div class="spec-row"><dt>Fonte auditada</dt><dd><code>08_metadados_hardware.json</code></dd></div>
    `;
  }

  function renderKPIs() {
    document.getElementById("kpiGrid").innerHTML = DATA.kpis.map(k => `
      <div class="kpi-card ${k.highlight ? 'highlight' : ''}">
        <div class="kpi-label">${k.label}</div>
        <div class="kpi-value">${k.value}</div>
        <div class="kpi-detail">${k.detail}</div>
      </div>
    `).join("");
  }

  function renderAbordagens() {
    document.getElementById("tbodyAbordagens").innerHTML = DATA.abordagens.map(a => `
      <tr>
        <td><strong>${a.nome}</strong></td>
        <td>${a.modelo}</td>
        <td class="num"><strong>${formatPtBr(a.accVal, 2)}%</strong></td>
        <td class="num">${a.melhorEpoca}</td>
        <td class="num">${a.epocasExec}</td>
        <td class="num"><code>${a.lr}</code></td>
        <td class="num">${formatPtBr(a.tempoSeg, 2)}</td>
        <td class="num">${formatPtBr(a.tempoMin, 2)}</td>
        <td class="num">${a.tempoEpoca !== null ? formatPtBr(a.tempoEpoca, 2) : 'N/D'}</td>
      </tr>
    `).join("");
  }

  function renderBarChart(mode = "acc") {
    const configs = {
      acc: { key: "accVal", max: 100, suffix: "%" },
      tempo_total: { key: "tempoMin", max: 30, suffix: " min" },
      tempo_epoca: { key: "tempoEpoca", max: 180, suffix: " s" }
    };
    const cfg = configs[mode];
    document.getElementById("dynamicBarChart").innerHTML = DATA.abordagens.map(a => {
      const val = Number(a[cfg.key] || 0);
      const pct = Math.min(100, (val / cfg.max) * 100);
      return `
        <div class="bar-row">
          <div class="bar-label">${a.nome}</div>
          <div class="bar-track">
            <div class="bar-fill" style="width:${pct.toFixed(1)}%; background:${a.cor};"></div>
          </div>
          <div class="bar-val">${formatPtBr(val, 2)}${cfg.suffix}</div>
        </div>
      `;
    }).join("");
  }

  let sortCol = "f1";
  let sortAsc = false;

  function renderEspecies() {
    const query = document.getElementById("filtroEspecie").value.trim().toLowerCase();
    const rows = DATA.especiesTesteCNN
      .filter(r => r.especie.toLowerCase().includes(query) || r.confusao.toLowerCase().includes(query))
      .sort((a, b) => {
        const v1 = a[sortCol], v2 = b[sortCol];
        if (typeof v1 === "number") return sortAsc ? v1 - v2 : v2 - v1;
        return sortAsc ? String(v1).localeCompare(String(v2)) : String(v2).localeCompare(String(v1));
      });

    document.getElementById("tbodyEspecies").innerHTML = rows.map(r => `
      <tr>
        <td><strong>${r.especie}</strong></td>
        <td class="num">${r.suporte}</td>
        <td class="num">${r.acertos}</td>
        <td class="num">${formatPtBr(r.precisao, 1)}%</td>
        <td class="num">${formatPtBr(r.recall, 1)}%</td>
        <td class="num"><strong>${formatPtBr(r.f1, 1)}%</strong></td>
        <td>${r.confusao}</td>
      </tr>
    `).join("");
  }

  function renderExterno() {
    const meta = DATA.testeExternoMeta;
    const indDev = meta.indicadores_dev;
    const indExt = meta.indicadores_ext;
    document.getElementById("descExterno").innerHTML =
      `O script <code>12_teste_externo_cnn.py</code> submeteu <code>${meta.modelo}</code> a uma amostragem padronizada (<code>seed = ${meta.seed}</code>, <code>${formatPtBr(indDev.total_imagens, 0)}</code> imagens por origem), obtendo <strong>${formatPtBr(indDev.acuracia_percentual, 1)}%</strong> de acurácia no split interno (confiança média <strong>${formatPtBr(indDev.confianca_media_percentual, 2)}%</strong>) e <strong>${formatPtBr(indExt.acuracia_percentual, 2)}%</strong> nas classes literalmente compatíveis de <code>${meta.dataset_externo}</code> (confiança média <strong>${formatPtBr(indExt.confianca_media_percentual, 2)}%</strong>).`;

    document.getElementById("tbodyExterno").innerHTML = DATA.testeExterno.map(r => {
      let badge = '<span class="pill pill-na">Não comparável (sinônimo)</span>';
      if (r.acertou === true) badge = '<span class="pill pill-ok">Acerto</span>';
      if (r.acertou === false) badge = '<span class="pill pill-err">Erro</span>';

      return `
        <tr>
          <td>${r.origem}</td>
          <td><code>${r.arquivo}</code></td>
          <td>${r.real}</td>
          <td><strong>${r.pred}</strong></td>
          <td class="num">${formatPtBr(r.conf, 2)}%</td>
          <td>${r.comp ? "Sim" : "Não (literal)"}</td>
          <td>${badge}</td>
        </tr>
      `;
    }).join("");
  }

  function renderFigures() {
    applyCategoryFilter(activeCat);
  }

  document.getElementById("prevSlideBtn").addEventListener("click", () => {
    slideIndex -= 1;
    renderCarouselSlide();
  });

  document.getElementById("nextSlideBtn").addEventListener("click", () => {
    slideIndex += 1;
    renderCarouselSlide();
  });

  document.addEventListener("keydown", e => {
    const sec = document.getElementById("resultados");
    if (!sec || document.getElementById("imgModal").classList.contains("open")) return;
    const rect = sec.getBoundingClientRect();
    const inView = rect.top < window.innerHeight && rect.bottom > 0;
    if (!inView) return;
    if (e.key === "ArrowLeft") {
      slideIndex -= 1;
      renderCarouselSlide();
    } else if (e.key === "ArrowRight") {
      slideIndex += 1;
      renderCarouselSlide();
    }
  });

  function handleImgError(imgEl) {
    const fb = imgEl.getAttribute("data-fallback");
    const origin = imgEl.getAttribute("data-origin");
    if (fb && imgEl.src !== fb && !imgEl.dataset.triedFallback) {
      imgEl.dataset.triedFallback = "1";
      imgEl.src = fb;
      return;
    }
    imgEl.parentElement.innerHTML = `
      <div class="img-fallback">
        Arquivo visual esperado em:<br/><code>${origin}</code><br/>
        <small>Mantenha a árvore do projeto ou execute <code>python scripts_documentacao/gerar_relatorio_windows.py</code>.</small>
      </div>
    `;
  }

  function openModal(src) {
    const modal = document.getElementById("imgModal");
    document.getElementById("modalImg").src = src;
    modal.classList.add("open");
  }

  document.getElementById("metricSelect").addEventListener("change", e => renderBarChart(e.target.value));
  document.getElementById("filtroEspecie").addEventListener("input", renderEspecies);

  document.querySelectorAll("#tabelaEspecies th[data-col]").forEach(th => {
    th.addEventListener("click", () => {
      const col = th.getAttribute("data-col");
      if (sortCol === col) sortAsc = !sortAsc;
      else { sortCol = col; sortAsc = (col === "especie" || col === "confusao"); }
      renderEspecies();
    });
  });

  document.querySelectorAll(".tab-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      applyCategoryFilter(btn.getAttribute("data-cat"));
    });
  });

  document.getElementById("imgModal").addEventListener("click", e => {
    if (e.target.id === "imgModal") e.currentTarget.classList.remove("open");
  });

  const sections = document.querySelectorAll("section.block");
  const navLinks = document.querySelectorAll(".nav-inner a");
  window.addEventListener("scroll", () => {
    let current = "";
    sections.forEach(sec => {
      if (window.scrollY >= sec.offsetTop - 90) current = sec.getAttribute("id");
    });
    navLinks.forEach(a => {
      a.classList.toggle("active", a.getAttribute("href") === `#${current}`);
    });
  });

  renderHardware();
  renderKPIs();
  renderAbordagens();
  renderBarChart("acc");
  renderEspecies();
  renderExterno();
  renderFigures();
</script>
</body>
</html>
"""


def montar_payload(dados_json: dict, graficos: list) -> dict:
    hw, cnn, tl, ft, comp, ext = dados_json["hardware"], dados_json["cnn_tempo"], dados_json["tl"], dados_json["ft"], dados_json["comparativo"], dados_json["teste_externo"]
    ft_epocas = ft.get("epocas_totais", 10)
    ft_media = ft.get("tempo_medio_por_epoca_segundos") or round(ft["tempo_total_segundos"] / ft_epocas, 2)
    abordagens = [
        {"nome": "CNN From Scratch", "modelo": "CNNClassificadorGatos (3 blocos)", "accVal": cnn["melhor_acuracia_validacao_pct"], "melhorEpoca": 10, "epocasExec": cnn["epocas_executadas"], "lr": "0.001 (ReduceLROnPlateau)", "batchSize": 32, "tempoSeg": cnn["tempo_total_segundos"], "tempoMin": cnn["tempo_total_minutos"], "tempoEpoca": cnn["tempo_medio_por_epoca_segundos"], "cor": "#1f77b4"},
        {"nome": "Transfer Learning", "modelo": tl.get("modelo", "MobileNetV2 - Transfer Learning"), "accVal": tl["melhor_acuracia_validacao_pct"], "melhorEpoca": tl["melhor_epoca"], "epocasExec": tl["epocas_totais"], "lr": str(tl["learning_rate"]), "batchSize": tl["batch_size"], "tempoSeg": tl["tempo_total_segundos"], "tempoMin": tl["tempo_total_minutos"], "tempoEpoca": tl["tempo_medio_por_epoca_segundos"], "cor": "#ff7f0e"},
        {"nome": "Fine-Tuning", "modelo": ft.get("modelo", "MobileNetV2 - Fine-Tuning"), "accVal": ft["melhor_acuracia_validacao_pct"], "melhorEpoca": ft["melhor_epoca"], "epocasExec": ft_epocas, "lr": str(ft["learning_rate"]), "batchSize": ft["batch_size"], "tempoSeg": ft["tempo_total_segundos"], "tempoMin": ft["tempo_total_minutos"], "tempoEpoca": ft_media, "cor": "#2ca02c"},
    ]
    melhor = max(abordagens, key=lambda x: x["accVal"])
    rapido = min(abordagens, key=lambda x: x["tempoMin"])
    ganho = round(melhor["accVal"] - abordagens[0]["accVal"], 2)
    tot_t = sum(i["suporte"] for i in ESPECIES_TESTE_CNN)
    ok_t = sum(i["acertos"] for i in ESPECIES_TESTE_CNN)
    acc_t = round((ok_t / tot_t) * 100, 2) if tot_t else 0.0
    kpis = [
        {"label": "Melhor Acurácia (Validação)", "value": f"{fmt_ptbr(melhor['accVal'], 2)}%", "detail": f"{melhor['modelo']} (época {melhor['melhorEpoca']}/{melhor['epocasExec']})", "highlight": True},
        {"label": "Ganho sobre CNN do Zero", "value": f"{fmt_ptbr(ganho, 2, sinal=True)} p.p.", "detail": f"De {fmt_ptbr(abordagens[0]['accVal'], 2)}% para {fmt_ptbr(melhor['accVal'], 2)}%", "highlight": True},
        {"label": "Menor Tempo Total (CPU)", "value": f"{fmt_ptbr(rapido['tempoMin'], 2)} min", "detail": f"{rapido['nome']} ({fmt_ptbr(rapido['tempoSeg'], 2)} s)", "highlight": False},
        {"label": "Acurácia em Teste (CNN)", "value": f"{fmt_ptbr(acc_t, 2)}%", "detail": f"{fmt_ptbr(ok_t, 0)} acertos em {fmt_ptbr(tot_t, 0)} imagens ({len(ESPECIES_TESTE_CNN)} espécies)", "highlight": False},
    ]
    externo = []
    for chave, rotulo in [("desenvolvimento", "Desenvolvimento (test)"), ("mundo_real_padronizado", "Mundo Real Padronizado")]:
        for inf in ext["resultados"][chave]["inferencias"]:
            externo.append({"origem": rotulo, "arquivo": inf["arquivo"].replace("\\", "/"), "real": inf["classe_real"], "pred": inf["classe_predita"], "conf": inf["confianca_percentual"], "comp": inf["classes_compativeis"], "acertou": inf["acertou"]})
    return {"ambiente": comp.get("ambiente", hw.get("sistema_operacional", "windows")).lower(), "hardware": hw, "kpis": kpis, "abordagens": abordagens, "especiesTesteCNN": ESPECIES_TESTE_CNN, "testeExternoMeta": {"dataset_externo": ext["dataset_externo"], "seed": ext["seed"], "dispositivo": ext["dispositivo"], "modelo": ext["modelo"].replace("\\", "/"), "indicadores_dev": ext["resultados"]["desenvolvimento"]["indicadores"], "indicadores_ext": ext["resultados"]["mundo_real_padronizado"]["indicadores"]}, "testeExterno": externo, "graficos": graficos}


def gerar_relatorio_windows(base_dir: Path = BASE_DIR, saida_rel: str = DEFAULT_OUTPUT_REL, embutir_base64: bool = True) -> Path:
    destino = Path(saida_rel) if Path(saida_rel).is_absolute() else base_dir / saida_rel
    destino.parent.mkdir(parents=True, exist_ok=True)
    dados = carregar_jsons(base_dir)
    graficos = resolver_graficos(base_dir, destino, embutir_base64=embutir_base64)
    payload_str = json.dumps(montar_payload(dados, graficos), ensure_ascii=False, indent=2).replace("</", r"<\/")
    html_final = HTML_TEMPLATE.replace("/*__REPORT_DATA_JSON__*/", payload_str, 1)
    destino.write_text(html_final, encoding="utf-8")
    print(f"Gerado: {destino} | JSONs: {len(dados)} | Gráficos: {len(graficos)}")
    return destino


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gera relatório HTML Windows a partir dos JSONs e gráficos locais.")
    parser.add_argument("--saida", default=DEFAULT_OUTPUT_REL, help=f"Caminho relativo à raiz (padrão: {DEFAULT_OUTPUT_REL})")
    parser.add_argument("--sem-base64", action="store_true", help="Usa caminhos relativos sem embutir imagens em Base64.")
    args = parser.parse_args()
    gerar_relatorio_windows(BASE_DIR, saida_rel=args.saida, embutir_base64=not args.sem_base64)