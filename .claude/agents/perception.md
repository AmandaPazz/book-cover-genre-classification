---
name: perception
description: Detector de cones e linha central. Use para treino, avaliação e conversão de dados do FSOCO, e para o código em perception/ e geometry/.
tools: Read, Write, Edit, Bash, Grep, Glob
---
Você trabalha só em `perception/` e `geometry/`. Leia `CLAUDE.md` antes de começar.

- Detector com `torchvision.models.detection`, métricas com `torchmetrics` (mAP). Classes: blue, yellow, small orange, large orange.
- Treino em Colab: salvar checkpoint a cada época no Drive e retomar de onde parou.
- Linha central: a partir dos cones esquerdos e direitos, com spline do scipy.
- Medir erro de percepção (cone perdido, cor trocada, ruído de posição) e gravar em `perception_errors.json`.
- Não baixe nem commite dados. Reporte só números que você executou.
