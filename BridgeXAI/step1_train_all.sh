#!/usr/bin/env bash
# =============================================================
# STEP 1 (SLOW, GPU): the four-architecture comparison.
# This is the experiment both reviewers demanded. It takes a long
# time. Start it, leave it running overnight, come back.
#
# HOW TO RUN:
#   bash step1_train_all.sh
# To do fewer runs first, change SEEDS below to "1 2 3".
# =============================================================
set -u

# Live output. Without this, Python block-buffers stdout when it is piped into
# tee, so the per-epoch lines only appear once the whole run has finished.
# PYTHONUNBUFFERED covers the environment; "python -u" below covers the case
# where the variable does not survive (some shells, some launchers).
export PYTHONUNBUFFERED=1

SEEDS="1 2 3"
DATASETS="human celegans gao"
DEVICE="auto"

mkdir -p Models logs
# RESUMABLE: a configuration whose checkpoint already exists is skipped, so you
# can Ctrl+C at any time and rerun this script to carry on where it stopped.
TOTAL=0
for d in $DATASETS; do for f in mul cat; do for n in 64 0; do for s in $SEEDS; do
  TOTAL=$((TOTAL+1)); done; done; done; done
DONE_N=0
echo "Training starts $(date). $TOTAL configurations in total."
echo "Already-trained configurations are skipped. Logs go to logs/"

for DS in $DATASETS; do
  PKL="preprocessed/preprocessed_${DS}_withbitinfo.pkl"
  if [ ! -f "$PKL" ]; then
    echo "!! SKIPPING $DS - missing $PKL (run the preprocess command first)"
    continue
  fi
  for FUSION in mul cat; do        # mul = original BridgeDPI, cat = your modified version
    for NODES in 64 0; do          # 64 = with bridge nodes, 0 = without
      for SEED in $SEEDS; do
        TAG="${DS}_${FUSION}_n${NODES}_s${SEED}"
        DONE_N=$((DONE_N+1))
        if ls Models/${TAG}_*.pkl >/dev/null 2>&1; then
          echo "[$DONE_N/$TOTAL] skip  $TAG (already trained)"
          continue
        fi
        echo "=== [$DONE_N/$TOTAL] TRAINING $TAG  ($(date +%H:%M)) ==="
        python -u main.py train --dataset "$DS" --preprocessed "$PKL" \
          --fusion "$FUSION" --node-num "$NODES" --device "$DEVICE" --seed "$SEED" \
          --save-path "Models/${TAG}" 2>&1 | tee "logs/train_${TAG}.log"
      done
    done
  done
done

echo
echo "Training finished $(date). Rerun this script any time; finished runs are skipped."
echo "Now collect the numbers for Table 2:"
echo "  python collect_table2.py"
