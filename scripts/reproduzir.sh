#!/usr/bin/env bash
# Reproduz o trabalho inteiro em CPU: treino do PPO (3 sementes), avaliação e figuras.
# Tempo de referência: ~15 min de treino por semente em 1 núcleo (3 em paralelo) + ~10 min de avaliação.
# Uso: bash scripts/reproduzir.sh            (treina do zero)
#      PULAR_TREINO=1 bash scripts/reproduzir.sh   (usa os modelos já salvos em modelos/)
set -euo pipefail
cd "$(dirname "$0")/.."
python -m pip install -r requirements.txt
if [ "${PULAR_TREINO:-0}" != "1" ]; then
  for s in 1 2 3; do python scripts/treinar_ppo.py --semente "$s" --passos 3000000 --saida modelos & done
  wait
fi
for c in PID Fuzzy Hibrido PPO-s1 PPO-s2 PPO-s3; do
  python scripts/avaliar.py --controlador "$c" --modelos modelos --saida resultados &
done
wait
python scripts/analisar.py
python scripts/tabelas_tex.py
echo "Pronto: resultados/ e figuras/ atualizados."
