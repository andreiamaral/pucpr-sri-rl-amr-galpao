"""Tabelas, testes estatísticos e figuras a partir de resultados/episodios.csv."""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy import stats

from amr_galpao.cenarios import CENARIOS

RES, FIG = "resultados", "figuras"
os.makedirs(FIG, exist_ok=True)
PARC = ["PID", "Fuzzy", "Hibrido", "PPO-s1", "PPO-s2", "PPO-s3"]
df = pd.concat([pd.read_csv(os.path.join(RES, "parciais", f"{c}.csv")) for c in PARC], ignore_index=True)
df.to_csv(os.path.join(RES, "episodios.csv"), index=False)
_tr = {}
for c in PARC:
    _tr.update(dict(np.load(os.path.join(RES, "parciais", f"{c}.npz"))))
df["grupo"] = df["controlador"].where(~df["controlador"].str.startswith("PPO"), "PPO")
ORDEM = ["PID", "Fuzzy", "Híbrido", "PPO"]
CORES = {"PID": "tab:blue", "Fuzzy": "tab:orange", "Híbrido": "tab:green", "PPO": "tab:red"}
CEN = list(CENARIOS)

# ---------------- resumo por controlador e cenário (média ± dp; métricas de tempo só nos sucessos)
def ms(x):
    x = x.dropna()
    return f"{x.mean():.2f} ± {x.std(ddof=1):.2f}" if len(x) > 1 else (f"{x.mean():.2f}" if len(x) else "—")

linhas = []
for cen in CEN:
    for g in ORDEM:
        d = df[(df.cenario == cen) & (df.grupo == g)]
        s = d[d.sucesso == 1]
        linhas.append(dict(cenario=cen, controlador=g, n=len(d), sucessos=int(d.sucesso.sum()),
                           taxa_sucesso=round(d.sucesso.mean() * 100, 1), colisoes=int(d.colisao.sum()),
                           tempo_esgotado=int((d.desfecho == "tempo_esgotado").sum()),
                           tempo_s=ms(s.tempo_s), comprimento_m=ms(s.comprimento_m),
                           suav_dw=ms(s.suav_dw_medio), folga_min_m=ms(s.folga_min_m)))
resumo = pd.DataFrame(linhas)
resumo.to_csv(os.path.join(RES, "resumo.csv"), index=False)

# PPO por semente de treino
porsem = df[df.grupo == "PPO"].groupby(["controlador", "cenario"]).sucesso.mean().unstack() * 100
porsem.round(1).to_csv(os.path.join(RES, "ppo_por_semente.csv"))

# ---------------- testes: PPO x Híbrido (melhor clássico com percepção de obstáculo)
testes = []
for cen in CEN:
    a = df[(df.cenario == cen) & (df.grupo == "PPO")]
    b = df[(df.cenario == cen) & (df.grupo == "Híbrido")]
    tab = [[int(a.sucesso.sum()), int(len(a) - a.sucesso.sum())], [int(b.sucesso.sum()), int(len(b) - b.sucesso.sum())]]
    _, p_suc = stats.fisher_exact(tab)
    row = dict(cenario=cen, ppo_sucesso=f"{tab[0][0]}/{len(a)}", hib_sucesso=f"{tab[1][0]}/{len(b)}", p_fisher_sucesso=p_suc)
    for m in ("tempo_s", "comprimento_m", "suav_dw_medio"):
        xa, xb = a[a.sucesso == 1][m], b[b.sucesso == 1][m]
        if len(xa) >= 3 and len(xb) >= 3:
            u, p = stats.mannwhitneyu(xa, xb, alternative="two-sided")
            row[f"p_mw_{m}"] = p
            row[f"mediana_ppo_{m}"] = float(xa.median()); row[f"mediana_hib_{m}"] = float(xb.median())
        else:
            row[f"p_mw_{m}"] = np.nan
    testes.append(row)
testes = pd.DataFrame(testes)
# correção de Holm sobre os 6 testes de sucesso
p = testes.p_fisher_sucesso.values; ordem = np.argsort(p); m = len(p); holm = np.empty(m); acc = 0
for k, i in enumerate(ordem):
    acc = max(acc, min(1.0, (m - k) * p[i])); holm[i] = acc
testes["p_holm_sucesso"] = holm
testes.to_csv(os.path.join(RES, "testes.csv"), index=False)

# ---------------- figura 1: trajetórias (semente de avaliação 1000; as 3 políticas PPO)
fig, axs = plt.subplots(2, 3, figsize=(12, 7))
for ax, cen in zip(axs.flat, CEN):
    c = CENARIOS[cen]
    for (cx, cy, w, h) in c["obst"]:
        ax.add_patch(Rectangle((cx - w / 2, cy - h / 2), w, h, color="0.55"))
    tr = _tr
    estilos = (("PID", "PID", CORES["PID"], "-"), ("Fuzzy", "Fuzzy", CORES["Fuzzy"], "--"),
               ("Híbrido", "Híbrido", CORES["Híbrido"], "-"), ("PPO s1", "PPO-s1", "#e41a1c", "-"),
               ("PPO s2", "PPO-s2", "#a50f15", ":"), ("PPO s3", "PPO-s3", "#fb6a4a", "-."))
    for rot, nome, cor, ls in estilos:
        t = tr[f"{nome}|{cen}|1000"]
        ax.plot(t[:, 0], t[:, 1], color=cor, lw=1.5, label=rot, ls=ls)
        ax.plot(t[-1, 0], t[-1, 1], "x", color=cor)
    ax.plot(*c["inicio"][:2], "ko", ms=5); ax.plot(*c["alvo"], "k*", ms=12)
    ax.set_title(cen.replace("_", " "), fontsize=10); ax.set_aspect("equal"); ax.autoscale_view()
    ax.tick_params(labelsize=7)
axs[0, 0].legend(fontsize=7, loc="lower left")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "trajetorias.png"), dpi=200); plt.close(fig)

# ---------------- figura 2: taxa de sucesso por cenário
fig, ax = plt.subplots(figsize=(7, 3))
x = np.arange(len(CEN)); wd = 0.2
for k, g in enumerate(ORDEM):
    v = [resumo[(resumo.cenario == c) & (resumo.controlador == g)].taxa_sucesso.iloc[0] for c in CEN]
    ax.bar(x + (k - 1.5) * wd, v, wd, label=g, color=CORES[g])
ax.set_xticks(x); ax.set_xticklabels([c.split("_", 1)[0] for c in CEN]); ax.set_ylabel("sucesso (%)")
ax.set_ylim(0, 105); ax.legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.22))
fig.tight_layout(); fig.savefig(os.path.join(FIG, "sucesso.png"), dpi=200); plt.close(fig)

# ---------------- figura 3: boxplots de tempo e suavidade (só sucessos)
fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
for ax, m, rot in ((axs[0], "tempo_s", "tempo até o alvo (s)"), (axs[1], "suav_dw_medio", "média |Δω| por passo (rad/s)")):
    dados, pos, cores = [], [], []
    for i, cen in enumerate(CEN):
        for k, g in enumerate(ORDEM):
            d = df[(df.cenario == cen) & (df.grupo == g) & (df.sucesso == 1)][m]
            if len(d):
                dados.append(d.values); pos.append(i + (k - 1.5) * 0.2); cores.append(CORES[g])
    bp = ax.boxplot(dados, positions=pos, widths=0.17, patch_artist=True, showfliers=False)
    for b, c in zip(bp["boxes"], cores):
        b.set_facecolor(c); b.set_alpha(0.7)
    ax.set_xticks(range(len(CEN))); ax.set_xticklabels([c.split("_", 1)[0] for c in CEN]); ax.set_ylabel(rot)
from matplotlib.patches import Patch
axs[0].legend(handles=[Patch(color=CORES[g], label=g) for g in ORDEM], fontsize=7, loc="upper left")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "boxplots.png"), dpi=200); plt.close(fig)

# ---------------- figura 4: curva de aprendizado (monitor do SB3)
fig, ax = plt.subplots(figsize=(6, 3))
curvas = {}
for pasta in sorted(glob.glob("modelos/ppo_s*")):
    fs = glob.glob(os.path.join(pasta, "monitor", "*.monitor.csv"))
    if not fs:
        continue
    mon = pd.concat([pd.read_csv(f, skiprows=1) for f in fs]).sort_values("t")
    mon["passos"] = mon.l.cumsum()
    r = mon.r.rolling(500, min_periods=50).mean()
    ax.plot(mon.passos / 1e6, r, label=os.path.basename(pasta).replace("ppo_s", "semente "))
    curvas[os.path.basename(pasta)] = dict(episodios=int(len(mon)), passos=int(mon.l.sum()),
                                          recompensa_media_ultimos_500=float(mon.r.tail(500).mean()))
ax.set_xlabel("passos de treino (milhões)"); ax.set_ylabel("recompensa por episódio\n(média móvel de 500)")
ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(os.path.join(FIG, "curva_aprendizado.png"), dpi=200); plt.close(fig)
json.dump(curvas, open(os.path.join(RES, "treino_resumo.json"), "w"), indent=2)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(resumo.to_string(index=False)); print(porsem.round(1)); print(testes.to_string(index=False)); print(curvas)
