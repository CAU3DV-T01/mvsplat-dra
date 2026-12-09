#!/usr/bin/env bash
# Loop 14: Deferred Reflection Adapter (DRA). Produces every DRA table and figure of the final report.
# Run from the repository root in the mvsplat environment (H100 server: source ~/nl_final/activate.sh), one stage at a time:
#   bash scripts/run_dra.sh cache | probe | maps | train | eval | extra | quick | datascale
# Data: datasets/re10k/test holds slim chunks made by scripts/slim_re10k.py from RE10K test chunks 000000-000199
# (even key parity: 3 pre-drawn training samples per scene; odd key parity: the frames of the official evaluation index).
# Times are for one H100 with a single CPU core (the server's limit), measured by the probe.
set -euo pipefail
cd "$(dirname "$0")/../MVSplat"
export PYTHONPATH=../analysis
O=../outputs/nl_methods
STEPS=${STEPS:-10000}      # set after the probe
CAP=${CAP:-150}            # minutes; safety stop of a training run (the checkpoint is saved at every validation)
PAR=${PAR:-1}              # 1: train R and L at the same time; 0: one after the other (decide from the probe)
mkdir -p ../logs
py() { python ../analysis/nl_dra.py "$@"; }

case "${1:-}" in
  cache)      # 3 samples (2 context + 3 target frames) from each even-parity scene of the slim chunks
    py cache $O/dra_cache_test --source test --max_scenes 3000 --per_scene 3 2>&1 | tee ../logs/dra_cache.log ;;
  probe)      # speed and memory of one training run
    py train $O/dra_probe --cache $O/dra_cache_test --feats R --steps 100 --val_every 50 --n_val 4 2>&1 | tee ../logs/dra_probe.log ;;
  maps)       # Marigold IID Lighting residual of every held-out target (evaluation regions); can run during training
    py maps $O/dra_maps ${LIMIT:+--limit $LIMIT} > ../logs/dra_maps.log 2>&1 ;;
  train)      # method (R) and key ablation (L): same cache, steps, seed and network size
    if [ "$PAR" = 1 ]; then
      py train $O/dra_R --cache $O/dra_cache_test --feats R --steps "$STEPS" --max_minutes "$CAP" > ../logs/dra_R.log 2>&1 &
      py train $O/dra_L --cache $O/dra_cache_test --feats L --steps "$STEPS" --max_minutes "$CAP" > ../logs/dra_L.log 2>&1 &
      wait
    else
      py train $O/dra_R --cache $O/dra_cache_test --feats R --steps "$STEPS" --max_minutes "$CAP" > ../logs/dra_R.log 2>&1
      py train $O/dra_L --cache $O/dra_cache_test --feats L --steps "$STEPS" --max_minutes "$CAP" > ../logs/dra_L.log 2>&1
    fi
    tail -n 3 ../logs/dra_R.log ../logs/dra_L.log ;;
  eval)       # held-out scenes (odd parity, official index): image metrics, regions, matched excess, beta maps; then R - L
    py eval $O/dra_R ${LIMIT:+--limit $LIMIT} > ../logs/dra_R_eval.log 2>&1
    py eval $O/dra_L ${LIMIT:+--limit $LIMIT} > ../logs/dra_L_eval.log 2>&1
    py compare $O/dra_R $O/dra_L
    py curves $O/dra_R $O/dra_L ;;
  extra)      # cost and qualitative panels
    py profile $O/dra_R
    py profile $O/dra_L
    py panels $O/dra_R ;;
  quick)      # fast iteration, ~10-15 min on the 1-core server: short training, then 200 held-out scenes (Marigold maps cached)
              # NAME=<run> [FEATS=R|L] [QSTEPS=3000] [LIMIT=200] [EXTRA="--lr 5e-4 ..."] bash scripts/run_dra.sh quick
    N=${NAME:?set NAME}
    py train $O/$N --cache $O/dra_cache_test --feats "${FEATS:-R}" --steps "${QSTEPS:-3000}" --val_every 1000 --n_val 16 ${EXTRA:-} > ../logs/$N.log 2>&1
    py eval $O/$N --limit "${LIMIT:-200}" > ../logs/${N}_eval.log 2>&1
    head -n 40 $O/$N/summary.txt ;;
  datascale)  # optional: the same method trained on 35 scenes of the same cache (the data regime of loops 3 to 13)
    py train $O/dra_R35 --cache $O/dra_cache_test --feats R --steps "$STEPS" --n_train_scenes 35 --max_minutes "$CAP" > ../logs/dra_R35.log 2>&1
    py eval $O/dra_R35 ${LIMIT:+--limit $LIMIT} > ../logs/dra_R35_eval.log 2>&1
    py compare $O/dra_R $O/dra_R35 ;;
  *) echo "usage: bash scripts/run_dra.sh cache|probe|maps|train|eval|extra|quick|datascale"; exit 1 ;;
esac
