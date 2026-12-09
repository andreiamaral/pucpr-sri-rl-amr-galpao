"""Treina a política PPO (stable-baselines3) na família de galpões sorteados. Só CPU.

Uso: python scripts/treinar_ppo.py --semente 1 --passos 1500000
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import CheckpointCallback

from amr_galpao.ambiente import GalpaoEnv

HIPER = dict(                  # hiperparâmetros (declarados antes da avaliação)
    learning_rate=3e-4, n_steps=1024, batch_size=256, n_epochs=10, gamma=0.99,
    gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5,
    policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128])),
)
N_ENVS = 8

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--semente", type=int, default=1)
    ap.add_argument("--passos", type=int, default=1_500_000)
    ap.add_argument("--saida", default="modelos")
    a = ap.parse_args()
    torch.set_num_threads(1)
    pasta = os.path.join(a.saida, f"ppo_s{a.semente}")
    os.makedirs(pasta, exist_ok=True)
    env = make_vec_env(lambda: GalpaoEnv(treino=True), n_envs=N_ENVS, seed=a.semente,
                       monitor_dir=os.path.join(pasta, "monitor"))
    modelo = PPO("MlpPolicy", env, seed=a.semente, device="cpu", verbose=0, **HIPER)
    t0 = time.time()
    modelo.learn(total_timesteps=a.passos,
                 callback=CheckpointCallback(250_000, os.path.join(pasta, "ckpt"), name_prefix="ppo"))
    modelo.save(os.path.join(pasta, "final"))
    json.dump(dict(semente=a.semente, passos=a.passos, n_envs=N_ENVS, segundos=round(time.time() - t0, 1),
                   hiper={k: str(v) for k, v in HIPER.items()}, torch=torch.__version__),
              open(os.path.join(pasta, "treino.json"), "w"), indent=2)
    print("ok", pasta, round(time.time() - t0, 1), "s")
