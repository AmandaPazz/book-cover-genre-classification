# Contexto do projeto

Trabalho em grupo de TASI (UESB, 2026.2), somente em simulação. Fluxo: detector de cones (PyTorch, anotações de caixas do FSOCO) -> linha central (`geometry/`) -> simulador (carro cinemático com pure pursuit, `sim/`) -> métricas -> dashboard estático que reproduz um JSON (`dashboard/`).

O escopo é provisório até o professor liberar as instruções oficiais. Em caso de conflito, as instruções do professor valem mais que este arquivo.

## Regras
- Nunca escrever que algo foi implementado ou testado no carro da CELINA. O trabalho é só simulação.
- Não inventar resultados, números, nomes de ferramentas nem licenças. O que não foi executado é dito como não executado.
- Conferir a licença antes de adicionar dependência ou dado e registrar em `docs/licencas.md`.
- Dados e pesos ficam fora do git (`data/`, `checkpoints/`). Segredos nunca entram no repositório (no Colab, usar Secrets).
- O repositório é privado. Nada vai para GitHub Pages, Hugging Face ou Kaggle sem decisão do grupo.

## Código
- Python 3.12 e PyTorch. Notebooks finos, que só chamam funções dos módulos.
- Comentar em português o que cada linha ou bloco faz e por quê, porque quem escreve está aprendendo.
- Funções pequenas, com um teste simples em `tests/` quando houver lógica.

## Contratos de dados (provisórios)
- `track.json`: pista real (cones e linha central verdadeira).
- `perception_errors.json`: probabilidade de perder cone, troca de cor e ruído de posição, medidos no detector.
- `run.json`: `meta`, `cones`, `true_centerline` e `runs` (cada run com `perception`, `centerline`, `detected`, `samples` e `metrics`).

## Git
- Conventional Commits (`feat:`, `fix:`, `docs:`, `chore:`, `test:`), um assunto por commit.
- Sem trailer Co-Authored-By de IA. O uso de IA é registrado em `docs/ia-log.md`.

## Texto
Português natural e direto, sem travessão.

## Agentes
Definidos em `.claude/agents/`: `perception`, `simulation` e `reviewer`. Cada um mexe só na sua área.
