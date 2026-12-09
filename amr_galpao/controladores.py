"""Controladores clássicos, portados da Atividade 4 (mesmos ganhos, funções de pertinência e limiares).

Fonte dos parâmetros: atividades/04_pid_fuzzy/{pid,fuzzy,hibrido}/resultados/predeclared_protocol.json
no repositório andreiamaral/pucpr-sri-trabalho-final.
Todos recebem a mesma informação que o PPO: varredura do LiDAR (36 feixes) e (rho, alpha) do alvo.
"""
import math
import numpy as np

from .ambiente import ANGULOS, DT, V_MAX, W_MAX

# ---------------------------------------------------------------- PID
class PIDEixo:
    def __init__(self, kp, ki, kd, tau=0.12, lim_int=1.0, umin=0.0, umax=1.0):
        self.kp, self.ki, self.kd, self.tau = kp, ki, kd, tau
        self.lim_int, self.umin, self.umax = lim_int, umin, umax
        self.reset()

    def reset(self):
        self.i = 0.0
        self.e_ant = None
        self.d = 0.0

    def __call__(self, e, dt=DT):
        if self.e_ant is not None:
            d_bruto = (e - self.e_ant) / dt
            a = dt / (self.tau + dt)                       # filtro passa-baixa da derivada
            self.d = self.d + a * (d_bruto - self.d)
        self.e_ant = e
        i_novo = float(np.clip(self.i + e * dt, -self.lim_int, self.lim_int))
        u = self.kp * e + self.ki * i_novo + self.kd * self.d
        u_sat = float(np.clip(u, self.umin, self.umax))
        if u == u_sat or (u > self.umax and e < 0) or (u < self.umin and e > 0):
            self.i = i_novo                                 # anti-windup condicional
        return u_sat


class PID:
    nome = "PID"
    GIRO_ENTRA, GIRO_SAI = 0.55, 0.20                       # rad (gate de giro da A4)

    def __init__(self):
        self.lin = PIDEixo(0.8, 0.03, 0.08, umin=0.0, umax=V_MAX)
        self.ang = PIDEixo(2.2, 0.05, 0.15, umin=-W_MAX, umax=W_MAX)
        self.girando = False

    def reset(self):
        self.lin.reset(); self.ang.reset(); self.girando = False

    def __call__(self, scan, rho, alpha):
        if abs(alpha) > self.GIRO_ENTRA:
            self.girando = True
        elif abs(alpha) < self.GIRO_SAI:
            self.girando = False
        w = self.ang(alpha)
        v = 0.0 if self.girando else self.lin(rho)
        if self.girando:
            self.lin.reset()
        return v, w

# ---------------------------------------------------------------- Fuzzy Mamdani
def mf(x, p):
    """Pertinência triangular ('tri', a, b, c) ou trapezoidal ('trap', a, b, c, d); x pode ser vetor."""
    x = np.asarray(x, dtype=float)
    if p[0] == "tri":
        a, b, c = p[1:]
        esq = np.where(b > a, (x - a) / max(b - a, 1e-12), (x >= b).astype(float))
        dir_ = np.where(c > b, (c - x) / max(c - b, 1e-12), (x <= b).astype(float))
        return np.clip(np.minimum(esq, dir_), 0, 1)
    a, b, c, d = p[1:]
    esq = (x - a) / (b - a) if b > a else np.where(x >= a, 1.0, 0.0)
    dir_ = (d - x) / (d - c) if d > c else np.where(x <= d, 1.0, 0.0)
    return np.clip(np.minimum(np.minimum(esq, 1.0), dir_), 0, 1)


def mamdani(graus_regras, saidas, universo):
    """graus_regras: lista de (grau, nome_saida). Implicação mín., agregação máx., centroide."""
    agg = np.zeros_like(universo)
    for g, s in graus_regras:
        agg = np.maximum(agg, np.minimum(g, mf(universo, saidas[s])))
    area = np.trapezoid(agg, universo)
    if area <= 1e-12:
        return 0.0
    return float(np.trapezoid(agg * universo, universo) / area)


PI = math.pi
FZ_DIST_IN = {"very_near": ("trap", 0.0, 0.0, 0.03, 0.10), "near": ("tri", 0.03, 0.15, 0.35),
              "far": ("trap", 0.15, 0.5, 4.0, 4.0)}
FZ_V_OUT = {"slow": ("tri", 0.0, 0.02, 0.04), "medium": ("tri", 0.03, 0.065, 0.10),
            "fast": ("trap", 0.09, 0.15, 0.15, 0.15)}
FZ_ALPHA_IN = {"NB": ("trap", -PI, -PI, -0.6, -0.15), "N": ("tri", -0.6, -0.15, 0.0),
               "Z": ("tri", -0.15, 0.0, 0.15), "P": ("tri", 0.0, 0.15, 0.6),
               "PB": ("trap", 0.15, 0.6, PI, PI)}
FZ_W_OUT = {"NF": ("trap", -0.8, -0.8, -0.65, -0.4), "NS": ("tri", -0.5, -0.25, 0.0),
            "Z": ("tri", -0.08, 0.0, 0.08), "PS": ("tri", 0.0, 0.25, 0.5),
            "PF": ("trap", 0.4, 0.65, 0.8, 0.8)}
U_V = np.linspace(0.0, 0.15, 301)
U_W = np.linspace(-0.8, 0.8, 401)


class Fuzzy:
    nome = "Fuzzy"
    GIRO_ENTRA, GIRO_SAI = 0.55, 0.20

    def __init__(self):
        self.girando = False

    def reset(self):
        self.girando = False

    def __call__(self, scan, rho, alpha):
        if abs(alpha) > self.GIRO_ENTRA:
            self.girando = True
        elif abs(alpha) < self.GIRO_SAI:
            self.girando = False
        r = min(rho, 4.0)
        gv = [(float(mf(r, FZ_DIST_IN[k])), s) for k, s in
              (("very_near", "slow"), ("near", "medium"), ("far", "fast"))]
        ga = [(float(mf(alpha, FZ_ALPHA_IN[k])), s) for k, s in
              (("NB", "NF"), ("N", "NS"), ("Z", "Z"), ("P", "PS"), ("PB", "PF"))]
        v = 0.0 if self.girando else mamdani(gv, FZ_V_OUT, U_V)
        w = mamdani(ga, FZ_W_OUT, U_W)
        return v, w

# ---------------------------------------------------------------- Híbrido PID + Fuzzy de desvio
AV_IN = {"front": {"blocked": ("trap", 0.12, 0.12, 0.40, 0.70), "clear": ("trap", 0.50, 0.90, 3.5, 3.5)},
         "side": {"close": ("trap", 0.12, 0.12, 0.30, 0.42), "ideal": ("tri", 0.30, 0.48, 0.70),
                  "far": ("trap", 0.48, 0.80, 3.5, 3.5)}}
AV_V_OUT = {"slow": ("tri", 0.0, 0.015, 0.03), "medium": ("tri", 0.02, 0.045, 0.07),
            "fast": ("trap", 0.06, 0.09, 0.10, 0.10)}
AV_W_OUT = {"toward_slow": ("tri", -0.5, -0.3, -0.1), "zero": ("tri", -0.1, 0.0, 0.1),
            "away_slow": ("tri", 0.1, 0.3, 0.5), "away_fast": ("trap", 0.4, 0.6, 0.65, 0.65)}
U_AV_V = np.linspace(0.0, 0.10, 201)
U_AV_W = np.linspace(-0.5, 0.65, 461)
GRAUS = np.degrees(ANGULOS)


def setores(scan):
    return {"front": float(scan[np.abs(GRAUS) <= 25].min()),
            "left": float(scan[(GRAUS >= 30) & (GRAUS <= 110)].min()),
            "right": float(scan[(GRAUS >= -110) & (GRAUS <= -30)].min())}


def corredor_livre(scan, rho, alpha, meia_largura=0.20):
    """Algum ponto do LiDAR dentro do corredor reto até o alvo (meia-largura 0,20 m)?"""
    rel = ANGULOS - alpha
    frente = scan * np.cos(rel)
    lateral = scan * np.sin(rel)
    bloq = (frente > 0) & (frente < rho) & (np.abs(lateral) < meia_largura)
    return not bool(bloq.any())


class Hibrido:
    nome = "Híbrido"
    ENTRA, SAI, EMERG, W_EMERG = 0.65, 0.85, 0.28, 0.65
    LIVRE_S, MIN_DESVIO_S = 0.4, 0.6

    def __init__(self):
        self.pid = PID()
        self.reset()

    def reset(self):
        self.pid.reset()
        self.modo = "PID"
        self.t = 0.0
        self.t_modo = 0.0
        self.t_livre = None
        self.sinal = 1

    def _troca(self, modo, s):
        self.modo = modo
        self.t_modo = self.t
        self.t_livre = None
        self.pid.reset()
        if modo == "DESVIO":
            self.sinal = 1 if s["left"] >= s["right"] else -1

    def __call__(self, scan, rho, alpha):
        self.t += DT
        s = setores(scan)
        livre = corredor_livre(scan, rho, alpha)
        emerg = s["front"] < self.EMERG
        if self.modo == "PID" and (emerg or (s["front"] < self.ENTRA and not livre)):
            self._troca("DESVIO", s)
        elif self.modo == "DESVIO":
            if s["front"] > self.SAI and livre:
                self.t_livre = self.t if self.t_livre is None else self.t_livre
                if self.t - self.t_livre >= self.LIVRE_S and self.t - self.t_modo >= self.MIN_DESVIO_S:
                    self._troca("PID", s)
            else:
                self.t_livre = None
        if self.modo == "PID":
            return self.pid(scan, rho, alpha)
        lado = s["right"] if self.sinal == 1 else s["left"]
        f = float(np.clip(s["front"], 0.12, 3.5)); l = float(np.clip(lado, 0.12, 3.5))
        fb, fc = float(mf(f, AV_IN["front"]["blocked"])), float(mf(f, AV_IN["front"]["clear"]))
        sc, si, sf = (float(mf(l, AV_IN["side"][k])) for k in ("close", "ideal", "far"))
        v = mamdani([(fb, "slow"), (min(fc, sc), "medium"), (min(fc, si), "fast"), (min(fc, sf), "medium")],
                    AV_V_OUT, U_AV_V)
        w = mamdani([(fb, "away_fast"), (min(fc, sc), "away_slow"), (min(fc, si), "zero"),
                     (min(fc, sf), "toward_slow")], AV_W_OUT, U_AV_W)
        w *= self.sinal
        if emerg:
            v, w = 0.0, self.sinal * self.W_EMERG
        return v, w

# ---------------------------------------------------------------- PPO (política treinada)
class PoliticaPPO:
    def __init__(self, caminho, nome="PPO"):
        from stable_baselines3 import PPO as _PPO
        self.modelo = _PPO.load(caminho, device="cpu")
        self.nome = nome

    def reset(self):
        pass

    def agir_obs(self, obs):
        a, _ = self.modelo.predict(obs, deterministic=True)
        return a
