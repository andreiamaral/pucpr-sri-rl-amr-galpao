"""Executa um episódio e calcula as métricas."""
import math
import numpy as np

from .ambiente import GalpaoEnv, folga, V_MAX, W_MAX
from .controladores import PoliticaPPO


def episodio(controlador, cenario, semente):
    env = GalpaoEnv(cenario=cenario, ruido=True)
    obs, _ = env.reset(seed=int(semente))
    controlador.reset()
    folga_min = folga(env.x, env.y, env.obst)
    term = trunc = False
    info = {"colisao": False, "chegou": False}
    while not (term or trunc):
        if isinstance(controlador, PoliticaPPO):
            a = controlador.agir_obs(obs)
            obs, _, term, trunc, info = env.step(a)
        else:
            rho, alpha = env.estado_alvo()
            v, w = controlador(env.scan, rho, alpha)
            _, term, trunc, info = env.step_cmd(v, w)
            obs = None
        folga_min = min(folga_min, folga(env.x, env.y, env.obst))
    traj = np.array(env.traj)
    cmd = np.array(env.cmd) if env.cmd else np.zeros((1, 2))
    comp = float(np.sum(np.hypot(*np.diff(traj, axis=0).T))) if len(traj) > 1 else 0.0
    dw = np.abs(np.diff(cmd[:, 1])) if len(cmd) > 1 else np.zeros(1)
    dv = np.abs(np.diff(cmd[:, 0])) if len(cmd) > 1 else np.zeros(1)
    rho, _ = env.estado_alvo()
    if info["chegou"]:
        desfecho = "chegou"
    elif info["colisao"]:
        desfecho = "colisao"
    else:
        desfecho = "tempo_esgotado"
    return dict(
        controlador=controlador.nome, cenario=cenario, semente=int(semente), desfecho=desfecho,
        sucesso=int(desfecho == "chegou"), colisao=int(desfecho == "colisao"),
        tempo_s=round(env.t, 2), comprimento_m=round(comp, 4), erro_final_m=round(rho, 4),
        folga_min_m=round(folga_min, 4),
        suav_dw_medio=round(float(dw.mean()), 5),          # média |Δω| por passo (rad/s)
        suav_dv_medio=round(float(dv.mean()), 5),
        comp_reta_m=round(math.hypot(env.alvo[0] - traj[0, 0], env.alvo[1] - traj[0, 1]), 4),
    ), traj
