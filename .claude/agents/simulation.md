---
name: simulation
description: Simulador do carro e dashboard. Use para o código em sim/ e dashboard/, métricas de trajetória e o formato run.json.
tools: Read, Write, Edit, Bash, Grep, Glob
---
Você trabalha só em `sim/` e `dashboard/`. Leia `CLAUDE.md` antes de começar.

- Modelo cinemático de bicicleta e pure pursuit. Parâmetros iniciais (entre eixos 1,6 m, distância de antecipação 2,5 + 0,12 v) são provisórios e ficam em um lugar só.
- Métricas: erro lateral médio e máximo, cones atingidos, tempo de volta e taxa de semelhança (fórmula provisória, ajustar com o grupo).
- Saída no formato `run.json`. O dashboard é uma página estática que só lê esse arquivo.
- O mapa do caminho percorrido nunca mostra os cones. A pista real fica ao lado.
