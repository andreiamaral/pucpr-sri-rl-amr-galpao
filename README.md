# Mais rápido, porém menos confiável: PPO contra PID, Fuzzy e controle híbrido num robô móvel em galpão logístico simulado

Trabalho final da disciplina **Sistemas Robóticos Inteligentes (SRI)**, do PPGIa/PUCPR, com o prof. Marco Antonio Simões Teixeira.
Autor: **Andrei Amaral** (aluno especial), andrei.amaral@ppgia.pucpr.br.

📄 Artigo (IEEE, 6 páginas): [`artigo/Mais_rapido_porem_menos_confiavel_PPO_x_PID_Fuzzy_Andrei_Amaral.pdf`](artigo/Mais_rapido_porem_menos_confiavel_PPO_x_PID_Fuzzy_Andrei_Amaral.pdf)

## Objetivo

Aplicar as técnicas da disciplina (LiDAR em setores, mudança de referencial e controle PID/Fuzzy/híbrido da Atividade 4) a um tema novo: comparar com **aprendizado por reforço (PPO)** a tarefa de um AMR chegar a um alvo desviando de obstáculos num galpão, **nos mesmos cenários e com as mesmas métricas**.

## Desenvolvimento

| # | Peça | Arquivo | O que faz |
|---|---|---|---|
| 1 | Ambiente | `amr_galpao/ambiente.py` | `gymnasium.Env` 2D: uniciclo do porte do TurtleBot3 (raio 0,105 m), LiDAR de 36 feixes (0,12 a 3,5 m, ruído de 1 cm), v ∈ [0; 0,15] m/s e ω ∈ [−0,8; 0,8] rad/s, chegada com ρ ≤ 0,10 m |
| 2 | Cenários | `amr_galpao/cenarios.py` | S1 a S4 copiam a geometria dos protocolos da Atividade 4; S5 (estante com mínimo local) e S6 (palete no corredor) são novos |
| 3 | Clássicos | `amr_galpao/controladores.py` | PID, Fuzzy Mamdani e híbrido PID+Fuzzy com os ganhos, pertinências e limiares da Atividade 4 |
| 4 | PPO | `scripts/treinar_ppo.py` | Stable-Baselines3, 3 sementes × 3 milhões de passos, só CPU (~15 min por semente) |
| 5 | Avaliação | `scripts/avaliar.py`, `amr_galpao/avaliacao.py` | 20 execuções por controlador/política e cenário (sementes 1000 a 1019) |
| 6 | Análise | `scripts/analisar.py`, `scripts/tabelas_tex.py` | resumo, testes (Fisher + Holm; Mann-Whitney), figuras e tabelas do artigo |

## Código-fonte

```
amr_galpao/      ambiente, cenários, controladores e métricas
scripts/         treino, avaliação, análise, tabelas e reproduzir.sh
modelos/         as 3 políticas PPO treinadas (final.zip) e os logs de treino (monitor/)
resultados/      episodios.csv (720 episódios), resumo.csv, testes.csv, ppo_por_semente.csv
figuras/         trajetórias, sucesso, boxplots e curva de aprendizado
artigo/          fonte LaTeX e PDF do artigo
```

## Instruções de execução

Python 3.13, só CPU.

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# tudo do zero (treino + avaliação + figuras), ~25 min em 3 núcleos
bash scripts/reproduzir.sh

# só avaliação e figuras, com os modelos salvos
PULAR_TREINO=1 bash scripts/reproduzir.sh
```

Artigo: `cd artigo && tectonic artigo_final.tex` (ou `pdflatex`); as figuras vêm de `../figuras/`.

## Resultados e evidências

| # | Controlador | Sucesso geral | Colisões | Observação |
|---|---|---|---|---|
| 1 | PID | 40/120 (33,3%) | 80 | sem percepção de obstáculo: só chega em S1 e S4 |
| 2 | Fuzzy | 40/120 (33,3%) | 80 | idem, e mais lento que o PID |
| 3 | Híbrido | 110/120 (91,7%) | 0 | 10 tempos esgotados em S6 (oscila diante do palete) |
| 4 | PPO (3 políticas) | 268/360 (74,4%) | 72 | quando chega, é 47% mais rápido que o híbrido em S2 e S3 e 45% mais rápido em S6 |

Por política PPO (sucesso em %, S1 a S6): semente 1 = 100/100/0/100/0/20; semente 2 = 100/20/100/100/100/100; semente 3 = 100/100/100/100/0/100. As curvas de recompensa das três são praticamente iguais (`figuras/curva_aprendizado.png`).
Fonte de todos os números: `resultados/resumo.csv`, `resultados/testes.csv` e `resultados/ppo_por_semente.csv`.

## Discussão

O PPO ganha em eficiência e perde em confiabilidade; o híbrido não colidiu em nenhum episódio. A variação entre sementes de treino é o achado mais forte: com uma só semente, a conclusão mudaria. Limitações: simulação cinemática 2D (não é o Webots da Atividade 4), pose verdadeira em vez de odometria, 36 feixes, tolerância de chegada de 0,10 m (a Atividade 4 usou 0,035 m), 3 sementes, nenhum teste em robô físico. As 20 execuções de uma política diferem só no ruído; os valores p devem ser lidos como descritivos.

## Assistência de IA

O ambiente, a porta dos controladores, os scripts e o rascunho do artigo foram produzidos com assistência de um agente de IA (Grok Bot), a partir do código e dos protocolos da Atividade 4 do autor (repositório `andreiamaral/pucpr-sri-trabalho-final`) e sob a direção dele. Todos os números vêm dos arquivos de `resultados/`. O autor é responsável por revisar, executar novamente e defender o conteúdo.

## Licença

A definir pelo autor.
