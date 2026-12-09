"""Gera as tabelas LaTeX do artigo direto dos CSVs (nenhum número é digitado à mão)."""
import os
import pandas as pd

RES = "resultados"
r = pd.read_csv(os.path.join(RES, "resumo.csv"))
t = pd.read_csv(os.path.join(RES, "testes.csv"))
ps = pd.read_csv(os.path.join(RES, "ppo_por_semente.csv"), index_col=0)
br = lambda s: str(s).replace(".", "{,}").replace("±", "$\\pm$").replace("—", "--")
nome = lambda c: c.split("_", 1)[0] + " " + c.split("_", 1)[1].replace("_", " ")

lin = []
for cen in r.cenario.unique():
    d = r[r.cenario == cen]
    for k, (_, x) in enumerate(d.iterrows()):
        cab = f"\\multirow{{4}}{{*}}{{{nome(cen)}}}" if k == 0 else ""
        lin.append(f"{cab} & {x.controlador} & {x.sucessos}/{x.n} & {x.colisoes} & {x.tempo_esgotado} & "
                   f"{br(x.tempo_s)} & {br(x.comprimento_m)} & {br(x.suav_dw)} \\\\")
    lin.append("\\midrule")
lin[-1] = "\\bottomrule"
open(os.path.join(RES, "tabela_resumo.tex"), "w").write("\n".join(lin) + "\n")

def fp(p):
    if pd.isna(p):
        return "--"
    return "$<$0{,}001" if p < 0.001 else f"{p:.3f}".replace(".", "{,}")
lin = []
for _, x in t.iterrows():
    lin.append(f"{nome(x.cenario)} & {x.ppo_sucesso} & {x.hib_sucesso} & {fp(x.p_fisher_sucesso)} & {fp(x.p_holm_sucesso)} & "
               f"{fp(x.p_mw_tempo_s)} & {fp(x.p_mw_suav_dw_medio)} \\\\")
open(os.path.join(RES, "tabela_testes.tex"), "w").write("\n".join(lin) + "\n")

lin = []
for idx, x in ps.iterrows():
    lin.append(idx.replace("PPO-s", "semente ") + " & " + " & ".join(f"{v:.0f}" for v in x.values) + " \\\\")
open(os.path.join(RES, "tabela_ppo_sementes.tex"), "w").write("\n".join(lin) + "\n")
print(open(os.path.join(RES, "tabela_resumo.tex")).read()[:600]); print(open(os.path.join(RES, "tabela_testes.tex")).read()); print(open(os.path.join(RES, "tabela_ppo_sementes.tex")).read())
