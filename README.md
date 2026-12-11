<p align="center">
  <img src="docs/img/capa.png" alt="Julgando o livro pela capa" width="640">
</p>

<h1 align="center">Julgando o livro pela capa</h1>

<p align="center">
  <b>Classificação de gênero literário a partir de capas de livros</b><br>
  Projeto final de Tópicos Avançados em Sistemas Inteligentes (TASI) · UESB · 2026<br>
  Prof. Charles Abreu Santana
</p>

<p align="center">
  <a href="entrega/Relatorio_Julgando_o_livro_pela_capa.pdf"><b>📄 Relatório (artigo)</b></a> ·
  <a href="#-resultados"><b>📊 Resultados</b></a> ·
  <a href="#-como-reproduzir"><b>⚙️ Como reproduzir</b></a> ·
  <a href="#-aplicação-web"><b>🖥️ Aplicação web</b></a>
</p>

---

## 👥 Equipe

| Integrante |
|---|
| Amanda Oliveira da Paz Santos |
| Ana Clara Veiga Prates |
| Iury Ramos Sodré |
| Luan Alves Lélis Costa |

## 🎯 O problema

Dá para saber o gênero de um livro só olhando a capa? Formulamos a pergunta como **classificação multiclasse de imagens**:

- **Entrada:** a imagem da capa (RGB).
- **Saída:** um entre **9 gêneros**: fantasia, terror, ficção científica, suspense/mistério, romance, memórias/biografia, história, quadrinhos e autoajuda/psicologia.
- **Métrica principal:** **macro-F1** (as classes têm o mesmo peso), além de acurácia, acurácia Top-3 e matriz de confusão. O acaso fica em 11,1% (Top-1) e 33,3% (Top-3).

## 🗂️ Conjunto de dados

Base construída pelo grupo a partir das APIs públicas da [Open Library](https://openlibrary.org) (livros em inglês publicados de 2000 a 2026). As capas pertencem às editoras e foram usadas apenas para fins acadêmicos. Por isso, as imagens **não** são versionadas aqui (detalhes em [`docs/data_sources.md`](docs/data_sources.md)).

| Etapa | Capas |
|---|---:|
| Obras coletadas | 22.286 |
| Obras com um único gênero (≤ 1.100 por gênero) | 9.900 |
| Após limpeza e deduplicação (MD5 + pHash) | 9.406 |
| **Base final balanceada (1.026 por gênero)** | **9.234** |
| Treino / validação / teste (70/15/15, agrupado por autor) | 6.462 / 1.386 / 1.386 |

A divisão foi feita **antes de qualquer treino**, com estratificação iterativa agrupada pelo autor, para que livros do mesmo autor ou da mesma série não fiquem em conjuntos diferentes.

## 🧠 Modelos comparados

| # | Abordagem | Resumo |
|---|---|---|
| 1 | **Atributos manuais + regressão logística** | 594 atributos (histograma HSV, estatísticas de cor, LBP e HOG), padronizados, com busca de `C` |
| 2 | **CNN própria (VGG-lite)** | 8 convoluções com BatchNorm, *pooling* adaptativo, *dropout*, AdamW, *label smoothing* e aumento de dados sem espelhamento horizontal |
| 3 | **Transferência com ResNet18** | Pesos da ImageNet, treino em duas fases (só a cabeça, depois ajuste fino de `layer3+layer4`), capas em 160×240 px |

Toda a seleção de modelos e hiperparâmetros usou **apenas treino e validação**. O teste foi avaliado **uma única vez**, só no modelo vencedor. O notebook 04 tem uma trava que impede avaliar outro modelo depois disso.

## 📊 Resultados

| Modelo | Conjunto | Acurácia | Macro-F1 | Top-3 |
|---|---|---:|---:|---:|
| Atributos + regressão logística (`C=0,01`) | Validação | 30,09% | 29,79% | — |
| CNN própria (VGG-lite) | Validação | 40,19% | 40,10% | 68,90% |
| ResNet18 (ajuste fino `layer3+4`) | Validação | 44,81% | 44,98% | 74,53% |
| **ResNet18 — modelo final** | **Teste (uma vez)** | **44,88%** | **44,69%** | **74,10%** |

O modelo final acerta **4 vezes mais que o acaso**, e em 3 de cada 4 capas o gênero certo está entre os três primeiros palpites. Na checagem de vazamento, removemos as 58 capas de teste cujo autor ou título também aparecia no treino. O macro-F1 ficou em 44,52%, então o efeito dessas capas é desprezível.

<table>
  <tr>
    <td align="center"><img src="docs/img/matriz.png" width="420"><br><sub>Matriz de confusão normalizada no teste</sub></td>
    <td align="center"><img src="docs/img/curvas.png" width="420"><br><sub>Curvas de treino (CNN e ResNet18)</sub></td>
  </tr>
</table>

### Análise de erros

Os erros não são aleatórios. Os pares mais confundidos são terror → fantasia, ficção científica → fantasia, fantasia → terror, história → autoajuda e biografia → história: só 5 das 72 células fora da diagonal somam 17% dos erros. Esses erros costumam vir com baixa confiança. Quadrinhos (F1 0,62), autoajuda (0,53) e romance (0,49) são os gêneros mais fáceis de reconhecer. O Grad-CAM mostra que mesmo os erros mais confiantes são plausíveis: o modelo segue as convenções visuais que aprendeu, e o erro está na capa atípica para o seu gênero.

<p align="center">
  <img src="docs/img/erros.png" width="720"><br>
  <sub>Galeria de capas mal classificadas pelo modelo final</sub>
</p>

<p align="center">
  <img src="docs/img/gradcam.png" width="720"><br>
  <sub>Grad-CAM: erros mais confiantes (acima) e acertos de romance (abaixo)</sub>
</p>

## ✅ Checklist da especificação

| Exigência | Onde está |
|---|---|
| **E1 — Modelo e código** | Este repositório: [`notebooks/`](notebooks), [`src/`](src), [`configs/`](configs) e [`tests/`](tests) |
| **E2 — Relatório (artigo, ≤ 10 páginas)** | [`entrega/Relatorio_Julgando_o_livro_pela_capa.pdf`](entrega/Relatorio_Julgando_o_livro_pela_capa.pdf) |
| **E3 — Slides (PDF)** | Entregues no Classroom junto com o relatório |
| Divisão treino/val./teste antes do treino; teste usado uma vez | [`step5_split_and_report.py`](src/pipeline/step5_split_and_report.py) e trava em [`04_final_test.ipynb`](notebooks/04_final_test.ipynb) |
| Métrica justificada + matriz de confusão | Macro-F1, Top-3 e matriz de confusão (notebook 04) |
| Seleção na validação, com o espaço testado | Notebooks 01 a 03 e tabela de candidatos no relatório |
| Análise de erros com hipóteses | [`05_explain_errors.ipynb`](notebooks/05_explain_errors.ipynb) e seção 3.3 do relatório |
| Versões das bibliotecas | [`results/versions/`](results/versions) e [`requirements.txt`](requirements.txt) |
| Pesos do modelo final salvos | `outputs/transfer_resnet18/model.pt` na pasta compartilhada do grupo no Google Drive (fora do git por tamanho) |
| Execuções completas dos notebooks | PDFs em [`results/`](results) |

## 📁 Estrutura do repositório

```
entrega/       Relatório final (PDF) e PASSO_A_PASSO.md da entrega no Classroom
notebooks/     Notebooks Colab: pipeline de dados e modelos (01 a 05)
src/pipeline/  Coleta, rotulagem, download, limpeza e divisão (etapas 1 a 5)
src/modeling/  Dados, atributos, modelos, treino, avaliação e explicabilidade
src/app/       Backend da aplicação web (detector de livro, inferência, análises)
src/utils/     Utilitários: configuração, cliente HTTP, checkpoints, logs
app/           Aplicação web em Streamlit (4 páginas)
configs/       Configuração do pipeline e regras de taxonomia (YAML)
docs/          Fontes de dados, números do dataset e imagens do README
results/       Notebooks executados (PDF), versões das bibliotecas e figuras
tests/         Testes unitários (pytest)
```

## ⚙️ Como reproduzir

### Ambiente local (Python 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q
```

### Pipeline de dados

Execute a partir da raiz do repositório. Cada etapa aceita `--data-dir` (padrão: `data/`).

```bash
python -m src.pipeline.step1_collect_metadata      --data-dir <pasta>   # metadados da Open Library
python -m src.pipeline.step2_consolidate_labels    --data-dir <pasta>   # gêneros por obra
python -m src.pipeline.step2b_select_single_label  --data-dir <pasta>   # só obras de um gênero
python -m src.pipeline.step3_download_covers       --data-dir <pasta>   # download das capas
python -m src.pipeline.step4_validate_clean        --data-dir <pasta>   # limpeza + MD5/pHash
python -m src.pipeline.step5_split_and_report      --data-dir <pasta>   # divisão 70/15/15 por autor
```

### Modelos no Google Colab

1. Abra o notebook pelo GitHub no Colab e use **Arquivo > Salvar uma cópia no Drive**.
2. Crie o segredo `GITHUB_TOKEN` no Colab (ícone de chave) enquanto o repositório for privado.
3. Adicione ao seu Drive os atalhos da pasta `tasi-book-covers` e do arquivo `tasi_images_clean.zip`.
4. Ambiente de execução: CPU para o 01 e GPU T4 para o 02 ao 05.
5. Rode em ordem: `01` → `02` → `03` → `04` (teste, uma vez) → `05` (análise de erros).

Os treinos usaram GPU Tesla T4 no Colab, com semente 42. As versões exatas estão em [`results/versions/`](results/versions): Python 3.13, PyTorch 2.14.1, torchvision 0.29.1, scikit-learn 1.6.1, scikit-image 0.25.2 e NumPy 2.4.6.

## 🖥️ Aplicação web

Como enriquecimento, o grupo criou uma aplicação em Streamlit (`app/streamlit_app.py`) com quatro páginas:

- **Classificar capa:** estante de "livros misteriosos" do teste ou envio de imagem, com Top-3, Grad-CAM e comparação entre os três modelos. No modo foto real, um detector (Faster R-CNN COCO, classe *book*, com recorte por contornos como alternativa) recorta o livro antes de classificar.
- **Resultados:** evolução na validação, matriz de confusão interativa, Top-1 × Top-3 por gênero e calibração.
- **Auditoria de erros:** pares mais confundidos, filtros e Grad-CAM sob demanda.
- **Dataset e fotos reais:** funil de curadoria, descartes da limpeza e testador em lote de fotos reais.

Para rodar, baixe a pasta `outputs/` do Drive do grupo para a raiz do repositório e execute:

```powershell
pip install -r app/requirements_app.txt
streamlit run app/streamlit_app.py
```

---

<p align="center"><sub>Uso acadêmico. As capas são de propriedade das respectivas editoras e não estão neste repositório.</sub></p>
