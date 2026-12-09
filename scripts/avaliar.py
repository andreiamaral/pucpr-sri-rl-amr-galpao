"""Avalia PID, Fuzzy, Híbrido e PPO (3 sementes de treino) nos 6 cenários, 20 execuções cada.

Sementes de avaliação 1000..1019 (as mesmas para todos os controladores; nunca usadas no treino).
Uso: python scripts/avaliar.py --controlador PID   (ou Fuzzy, Hibrido, PPO-s1, PPO-s2, PPO-s3)
Saídas: resultados/parciais/<controlador>.csv e .npz (scripts/analisar.py junta tudo)
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np

from amr_galpao.cenarios import CENARIOS
from amr_galpao.controladores import PID, Fuzzy, Hibrido, PoliticaPPO
from amr_galpao.avaliacao import episodio

SEMENTES_AVAL = list(range(1000, 1020))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelos", default="modelos")
    ap.add_argument("--controlador", required=True)
    ap.add_argument("--arquivo_modelo", default="final.zip")
    ap.add_argument("--saida", default="resultados")
    a = ap.parse_args()
    pasta = os.path.join(a.saida, "parciais")
    os.makedirs(pasta, exist_ok=True)
    fab = {"PID": PID, "Fuzzy": Fuzzy, "Hibrido": Hibrido}
    if a.controlador in fab:
        ctrls = [fab[a.controlador]()]
    else:
        s = a.controlador.split("-s")[1]
        ctrls = [PoliticaPPO(os.path.join(a.modelos, f"ppo_s{s}", a.arquivo_modelo), nome=f"PPO-s{s}")]
    linhas, trajs = [], {}
    for c in ctrls:
        for cen in CENARIOS:
            for sem in SEMENTES_AVAL:
                r, tr = episodio(c, cen, sem)
                linhas.append(r)
                trajs[f"{c.nome}|{cen}|{sem}"] = tr.astype(np.float32)
            ok = sum(l["sucesso"] for l in linhas if l["controlador"] == c.nome and l["cenario"] == cen)
            print(f"{c.nome:10s} {cen:22s} sucesso {ok}/{len(SEMENTES_AVAL)}", flush=True)
    with open(os.path.join(pasta, f"{a.controlador}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0].keys()))
        w.writeheader(); w.writerows(linhas)
    np.savez_compressed(os.path.join(pasta, f"{a.controlador}.npz"), **trajs)
    print("ok", len(linhas), "episódios")
