"""Cenários de avaliação.

S1 a S4 reproduzem a geometria da Atividade 4 (repositório pucpr-sri-trabalho-final,
arquivos atividades/04_pid_fuzzy/*/resultados/predeclared_protocol.json):
  - livre, desvio_esq, desvio_dir: protocolo do híbrido (alvo (2,4; 0) m, caixa 0,45 x 0,65 m em (1,2; 0)
    e barreira lateral 1,2 x 0,25 m em (0,6; -/+0,65)).
  - atras: protocolo do PID, alvo (-0,8; -0,6) m (exige girar antes de andar).
S5 e S6 são novos (galpão logístico com estantes porta-paletes).
Cada obstáculo é um retângulo alinhado aos eixos: (cx, cy, largura_x, largura_y).
"""

# paredes externas do galpão (retângulos finos) geradas a partir dos limites
def paredes(xmin, xmax, ymin, ymax, esp=0.1):
    return [
        ((xmin + xmax) / 2, ymin - esp / 2, xmax - xmin + 2 * esp, esp),
        ((xmin + xmax) / 2, ymax + esp / 2, xmax - xmin + 2 * esp, esp),
        (xmin - esp / 2, (ymin + ymax) / 2, esp, ymax - ymin),
        (xmax + esp / 2, (ymin + ymax) / 2, esp, ymax - ymin),
    ]

CAIXA_A4 = (1.2, 0.0, 0.45, 0.65)
BARREIRA_DIR_A4 = (0.6, -0.65, 1.2, 0.25)
BARREIRA_ESQ_A4 = (0.6, 0.65, 1.2, 0.25)

LIM_A4 = (-1.5, 3.5, -1.8, 1.8)

CENARIOS = {
    "S1_livre": dict(inicio=(0.0, 0.0, 0.0), alvo=(2.4, 0.0),
                     obst=paredes(*LIM_A4), timeout=90.0, origem="A4 híbrido 'free'"),
    "S2_desvio_esq": dict(inicio=(0.0, 0.0, 0.0), alvo=(2.4, 0.0),
                          obst=paredes(*LIM_A4) + [CAIXA_A4, BARREIRA_DIR_A4], timeout=90.0,
                          origem="A4 híbrido 'avoid_left'"),
    "S3_desvio_dir": dict(inicio=(0.0, 0.0, 0.0), alvo=(2.4, 0.0),
                          obst=paredes(*LIM_A4) + [CAIXA_A4, BARREIRA_ESQ_A4], timeout=90.0,
                          origem="A4 híbrido 'avoid_right'"),
    "S4_atras": dict(inicio=(0.0, 0.0, 0.0), alvo=(-0.8, -0.6),
                     obst=paredes(*LIM_A4), timeout=45.0, origem="A4 PID 'behind'"),
    # S5: estante de 3,9 m encostada na parede esquerda; o alvo está no corredor vizinho
    # (o robô precisa contornar a ponta da estante: mínimo local para controle reativo)
    "S5_corredor_vizinho": dict(inicio=(0.0, 0.0, 0.0), alvo=(0.0, 1.6),
                                obst=paredes(-1.0, 4.6, -1.0, 2.6) + [(0.95, 0.8, 3.9, 0.5)],
                                timeout=120.0, origem="novo (galpão)"),
    # S6: corredor de 1,4 m entre estantes, com um palete invadindo metade do corredor
    "S6_palete_corredor": dict(inicio=(0.0, 0.0, 0.0), alvo=(3.6, 0.0),
                               obst=paredes(-0.8, 4.4, -1.6, 1.6) + [
                                   (1.8, 1.05, 5.2, 0.7), (1.8, -1.05, 5.2, 0.7),
                                   (1.8, 0.35, 0.6, 0.6)],
                               timeout=90.0, origem="novo (galpão)"),
}
