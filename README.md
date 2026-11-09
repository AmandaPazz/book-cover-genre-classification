# tasi-2026-trabalho

Trabalho em grupo da disciplina Tópicos Avançados em Sistemas Inteligentes (UESB, 2026.2). A proposta é treinar um detector de cones em PyTorch, estimar a linha central de uma pista a partir dos cones detectados e simular um carro seguindo essa linha, comparando o caminho percorrido com a pista real. Tudo em simulação. Escopo provisório, sujeito às instruções oficiais da disciplina.

## Ambiente

```
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Estrutura: `perception/` (detector), `geometry/` (linha central), `sim/` (simulador), `dashboard/` (visualização), `tests/`, `docs/`.
