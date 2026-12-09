"""Ambiente Gymnasium: AMR diferencial (tipo TurtleBot3 Burger) num galpão 2D com LiDAR simulado.

Cinemática de uniciclo integrada a 50 Hz (4 subpassos por passo de controle de 0,1 s).
LiDAR: 36 feixes em 360 graus, alcance 0,12 a 3,5 m (valores do LDS-01 do TurtleBot3),
com ruído gaussiano. Saturação dos comandos igual à da Atividade 4: v em [0; 0,15] m/s e
omega em [-0,8; 0,8] rad/s.
"""
import math
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .cenarios import CENARIOS, paredes

RAIO_ROBO = 0.105          # raio do Burger (m)
DT = 0.1                   # passo de controle (s)
SUBPASSOS = 4
N_FEIXES = 36
ALCANCE_MIN, ALCANCE_MAX = 0.12, 3.5
V_MAX, W_MAX = 0.15, 0.8   # mesmos limites da Atividade 4
TOL_CHEGADA = 0.10         # m (critério de navegação; a A4 usava 0,035 m com PID fino)
ANGULOS = np.linspace(-math.pi, math.pi, N_FEIXES, endpoint=False)


def raycast(x, y, th, obst, angulos=ANGULOS, rmax=ALCANCE_MAX):
    """Distância de cada feixe ao retângulo mais próximo (método dos slabs, vetorizado)."""
    if len(obst) == 0:
        return np.full(len(angulos), rmax)
    o = np.asarray(obst, dtype=float)
    lo_x, hi_x = o[:, 0] - o[:, 2] / 2, o[:, 0] + o[:, 2] / 2
    lo_y, hi_y = o[:, 1] - o[:, 3] / 2, o[:, 1] + o[:, 3] / 2
    a = th + angulos
    dx, dy = np.cos(a)[:, None], np.sin(a)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        idx = np.where(np.abs(dx) < 1e-12, 1e12, 1.0 / dx)
        idy = np.where(np.abs(dy) < 1e-12, 1e12, 1.0 / dy)
        t1, t2 = (lo_x - x) * idx, (hi_x - x) * idx
        t3, t4 = (lo_y - y) * idy, (hi_y - y) * idy
    tmin = np.maximum(np.minimum(t1, t2), np.minimum(t3, t4))
    tmax = np.minimum(np.maximum(t1, t2), np.maximum(t3, t4))
    hit = (tmax >= np.maximum(tmin, 0.0))
    t = np.where(tmin > 0, tmin, tmax)
    t = np.where(hit & (t > 0), t, np.inf)
    return np.minimum(t.min(axis=1), rmax)


def colide(x, y, obst, r=RAIO_ROBO):
    """Círculo do robô intercepta algum retângulo?"""
    if len(obst) == 0:
        return False
    o = np.asarray(obst, dtype=float)
    px = np.clip(x, o[:, 0] - o[:, 2] / 2, o[:, 0] + o[:, 2] / 2)
    py = np.clip(y, o[:, 1] - o[:, 3] / 2, o[:, 1] + o[:, 3] / 2)
    return bool(np.any((px - x) ** 2 + (py - y) ** 2 < r * r))


def folga(x, y, obst):
    """Distância da borda do robô ao obstáculo mais próximo."""
    o = np.asarray(obst, dtype=float)
    px = np.clip(x, o[:, 0] - o[:, 2] / 2, o[:, 0] + o[:, 2] / 2)
    py = np.clip(y, o[:, 1] - o[:, 3] / 2, o[:, 1] + o[:, 3] / 2)
    return float(np.sqrt(((px - x) ** 2 + (py - y) ** 2).min()) - RAIO_ROBO)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def cenario_aleatorio(rng):
    """Galpão sorteado para o treino do PPO (família de cenários; os 6 de teste não são sorteados)."""
    tipo = rng.integers(0, 4)
    if tipo == 0:  # estilo A4: caixa à frente e talvez barreira lateral
        lim = (-1.5, 3.5, -1.8, 1.8)
        ob = paredes(*lim)
        if rng.random() < 0.8:
            cx = rng.uniform(0.8, 1.8); cy = rng.uniform(-0.3, 0.3)
            ob.append((cx, cy, rng.uniform(0.3, 0.6), rng.uniform(0.4, 0.8)))
            if rng.random() < 0.6:
                s = rng.choice([-1, 1])
                ob.append((rng.uniform(0.4, 0.9), s * rng.uniform(0.55, 0.8), rng.uniform(0.8, 1.4), 0.25))
        ini = (rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3), rng.uniform(-math.pi, math.pi))
        alvo = (rng.uniform(1.8, 3.0), rng.uniform(-1.2, 1.2)) if rng.random() < 0.7 else \
               (rng.uniform(-1.2, 1.0), rng.uniform(-1.4, 1.4))
    elif tipo == 1:  # estante encostada numa parede, alvo atrás dela
        lim = (-1.0, 4.6, -1.0, 2.6)
        ob = paredes(*lim)
        comp = rng.uniform(2.0, 4.2)
        if rng.random() < 0.5:
            ob.append((-1.0 + comp / 2, 0.8, comp, 0.5))
        else:
            ob.append((4.6 - comp / 2, 0.8, comp, 0.5))
        ini = (rng.uniform(-0.5, 4.0), rng.uniform(-0.6, 0.2), rng.uniform(-math.pi, math.pi))
        alvo = (rng.uniform(-0.5, 4.0), rng.uniform(1.4, 2.2))
        if rng.random() < 0.5:
            ini, alvo = (alvo[0], alvo[1], ini[2]), (ini[0], ini[1])
    elif tipo == 2:  # corredor entre estantes com paletes
        lim = (-0.8, 4.4, -1.6, 1.6)
        ob = paredes(*lim)
        w = rng.uniform(1.2, 1.8) / 2
        ob += [(1.8, w + 0.35, 5.2, 0.7), (1.8, -w - 0.35, 5.2, 0.7)]
        for _ in range(rng.integers(0, 3)):
            s = rng.choice([-1, 1])
            ob.append((rng.uniform(0.8, 3.0), s * (w - 0.3), rng.uniform(0.4, 0.7), rng.uniform(0.4, 0.6)))
        ini = (rng.uniform(-0.3, 0.3), rng.uniform(-0.2, 0.2), rng.uniform(-0.8, 0.8))
        alvo = (rng.uniform(3.0, 4.0), rng.uniform(-0.3, 0.3))
        if rng.random() < 0.3:
            ini, alvo = (alvo[0], alvo[1], wrap(ini[2] + math.pi)), (ini[0], ini[1])
    else:  # área aberta com caixas espalhadas
        lim = (-1.5, 4.5, -2.5, 2.5)
        ob = paredes(*lim)
        for _ in range(rng.integers(2, 7)):
            ob.append((rng.uniform(-0.5, 3.5), rng.uniform(-2.0, 2.0), rng.uniform(0.3, 0.8), rng.uniform(0.3, 0.8)))
        ini = (rng.uniform(-1.2, 0.0), rng.uniform(-2.0, 2.0), rng.uniform(-math.pi, math.pi))
        alvo = (rng.uniform(2.5, 4.2), rng.uniform(-2.2, 2.2))
    return dict(inicio=ini, alvo=alvo, obst=ob, timeout=120.0)


class GalpaoEnv(gym.Env):
    """Observação (41): 36 feixes normalizados, distância ao alvo normalizada, sin e cos do erro
    de rumo, e a última ação (v, omega) normalizada. Ação (2) em [-1, 1]: v e omega."""

    metadata = {"render_modes": []}

    def __init__(self, cenario=None, ruido=True, treino=False):
        super().__init__()
        self.nome_cenario = cenario
        self.ruido = ruido
        self.treino = treino
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(N_FEIXES + 5,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

    # ---------- utilidades ----------
    def _scan(self):
        r = raycast(self.x, self.y, self.th, self.obst)
        if self.ruido:
            r = r + self.np_random.normal(0.0, 0.01, size=r.shape)
        return np.clip(r, ALCANCE_MIN, ALCANCE_MAX)

    def estado_alvo(self):
        dx, dy = self.alvo[0] - self.x, self.alvo[1] - self.y
        rho = math.hypot(dx, dy)
        alpha = wrap(math.atan2(dy, dx) - self.th)
        return rho, alpha

    def _obs(self):
        rho, alpha = self.estado_alvo()
        o = np.concatenate([
            self.scan / ALCANCE_MAX * 2 - 1,
            [min(rho, 5.0) / 5.0 * 2 - 1, math.sin(alpha), math.cos(alpha),
             self.v / V_MAX * 2 - 1, self.w / W_MAX],
        ])
        return o.astype(np.float32)

    # ---------- API Gymnasium ----------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if self.treino or self.nome_cenario is None:
            c = cenario_aleatorio(self.np_random)
        else:
            c = CENARIOS[self.nome_cenario]
        self.obst = list(c["obst"])
        self.alvo = tuple(c["alvo"])
        self.timeout = c["timeout"]
        x0, y0, th0 = c["inicio"]
        if self.ruido:  # pequena variação da pose inicial entre execuções
            x0 += self.np_random.uniform(-0.05, 0.05)
            y0 += self.np_random.uniform(-0.05, 0.05)
            th0 += self.np_random.uniform(-0.1, 0.1)
        # no treino, garante início e alvo livres
        tent = 0
        while self.treino and (colide(x0, y0, self.obst, RAIO_ROBO + 0.08) or
                               colide(self.alvo[0], self.alvo[1], self.obst, RAIO_ROBO + 0.08) or
                               math.hypot(self.alvo[0] - x0, self.alvo[1] - y0) < 0.5):
            c = cenario_aleatorio(self.np_random)
            self.obst, self.alvo, self.timeout = list(c["obst"]), tuple(c["alvo"]), c["timeout"]
            x0, y0, th0 = c["inicio"]
            tent += 1
        self.x, self.y, self.th = float(x0), float(y0), float(wrap(th0))
        self.v = self.w = 0.0
        self.t = 0.0
        self.scan = self._scan()
        self.rho_ant, _ = self.estado_alvo()
        self.traj = [(self.x, self.y)]
        self.cmd = []
        return self._obs(), {}

    def step_cmd(self, v, w):
        """Aplica comando físico (m/s, rad/s) já saturado."""
        v = float(np.clip(v, 0.0, V_MAX))
        w = float(np.clip(w, -W_MAX, W_MAX))
        dw = w - self.w
        self.v, self.w = v, w
        va, wa = v, w
        if self.ruido:  # erro de atuação de 5% (escorregamento, roda)
            va *= 1 + self.np_random.normal(0, 0.05)
            wa *= 1 + self.np_random.normal(0, 0.05)
        h = DT / SUBPASSOS
        colisao = False
        for _ in range(SUBPASSOS):
            self.x += va * math.cos(self.th) * h
            self.y += va * math.sin(self.th) * h
            self.th = wrap(self.th + wa * h)
            if colide(self.x, self.y, self.obst):
                colisao = True
                break
        self.t += DT
        self.traj.append((self.x, self.y))
        self.cmd.append((v, w))
        self.scan = self._scan()
        rho, alpha = self.estado_alvo()
        chegou = rho <= TOL_CHEGADA
        tempo_esgotado = self.t >= self.timeout
        # ---- recompensa (usada só pelo PPO; os clássicos ignoram) ----
        r = 5.0 * (self.rho_ant - rho)               # progresso em direção ao alvo
        r -= 0.005                                    # custo de tempo
        r -= 0.02 * abs(dw) / (2 * W_MAX)             # suavidade (variação de omega)
        dmin = float(self.scan.min())
        if dmin < 0.30:
            r -= 0.05 * (0.30 - dmin) / 0.30          # proximidade de obstáculo
        if colisao:
            r -= 10.0
        if chegou:
            r += 10.0
        self.rho_ant = rho
        info = dict(colisao=colisao, chegou=chegou, rho=rho, alpha=alpha)
        return r, colisao or chegou, tempo_esgotado and not (colisao or chegou), info

    def step(self, acao):
        a = np.clip(np.asarray(acao, dtype=float), -1, 1)
        v = (a[0] + 1) / 2 * V_MAX
        w = a[1] * W_MAX
        r, term, trunc, info = self.step_cmd(v, w)
        return self._obs(), r, term, trunc, info
