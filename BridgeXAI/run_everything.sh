#!/usr/bin/env bash
# =============================================================
#  RUN EVERYTHING AND COLLECT IT IN ONE FOLDER
#
#  bash run_everything.sh
#
#  Each command is logged separately to report/logs/<name>.log and a
#  PASS/FAIL table is printed at the end. Nothing stops the run: if one
#  command fails the rest still execute, so one pass gives a complete
#  picture of what works and what does not.
#
#  When it finishes you get report_<date>.zip -- send me that file.
# =============================================================
set -u

# ---- edit these lines if you need to --------------------------------------
CKPT_GAO=""        # leave empty to auto-detect, or e.g. Models/BridgeDTI_gao_970.pkl
CKPT_HUMAN=""
CKPT_CELEGANS=""
FUSION="cat"       # architecture the above checkpoints were trained with
SAMPLE=256         # lower to 128 or 64 if you hit CUDA out of memory
RUNS=3             # stratified repetitions per analysis
# ---------------------------------------------------------------------------
#
# RESUMABLE. Each step writes a marker in .done/ when it succeeds, and finished
# steps are skipped on the next run. So if the machine dies, or one step fails
# and you fix it, just run the script again: it picks up where it stopped.
#
#   bash run_everything.sh              resume (default)
#   bash run_everything.sh --fresh      ignore all markers, redo everything
#   bash run_everything.sh --redo NAME  redo one step, e.g. --redo D_atomfin_export_human
#   bash run_everything.sh --list       show what is done and what is pending
# ---------------------------------------------------------------------------

export MPLBACKEND=Agg
export BRIDGEXAI_SAVE_FIGS=1
export BRIDGEXAI_FIG_DIR=results/figures
export PYTHONUNBUFFERED=1          # so progress bars appear live in the logs

DONE_DIR=".done"
PERSIST_LOGS="logs_all"
mkdir -p "$DONE_DIR" "$PERSIST_LOGS"

FRESH=0
REDO=""
case "${1:-}" in
  --fresh) FRESH=1 ;;
  --redo)  REDO="${2:-}" ;;
  --list)
    echo "completed steps:"
    ls -1 "$DONE_DIR" 2>/dev/null | sed 's/^/  DONE  /' || echo "  (none)"
    echo
    echo "delete a marker in $DONE_DIR/ to force that step to rerun."
    exit 0 ;;
  "") ;;
  *) echo "unknown option: $1"; echo "use --fresh, --redo NAME, or --list"; exit 1 ;;
esac
if [ "$FRESH" = "1" ]; then
  echo "--fresh: clearing all completion markers"
  rm -f "$DONE_DIR"/*.done 2>/dev/null
fi
if [ -n "$REDO" ]; then
  echo "--redo: clearing marker for $REDO"
  rm -f "$DONE_DIR/${REDO}.done"
fi

STAMP=$(date +%Y%m%d_%H%M)
REPORT="report_${STAMP}"
mkdir -p "$REPORT/logs" "$REPORT/results" "$REPORT/figures"
SUMMARY="$REPORT/SUMMARY.txt"
: > "$SUMMARY"

say () { echo "$@" | tee -a "$SUMMARY"; }

say "BridgeXAI full run - $(date)"
probe () { python -c "$2" 2>&1 | tail -1; }
say "python: $(probe python 'import sys;print(sys.version.split()[0])')"
say "torch:  $(probe torch 'import torch;print(torch.__version__, "cuda", torch.cuda.is_available())')"
say "rdkit:  $(probe rdkit 'import rdkit;print(rdkit.__version__)')"
say "captum: $(probe captum 'import captum;print(captum.__version__)')"
say ""

STEP_N=0
run () {           # run <name> <command...>
  local name="$1"; shift
  # force unbuffered python so progress appears live rather than at the end
  if [ "${1:-}" = "python" ]; then shift; set -- python -u "$@"; fi
  local marker="$DONE_DIR/${name}.done"
  local log="$PERSIST_LOGS/${name}.log"
  STEP_N=$((STEP_N + 1))

  if [ -f "$marker" ]; then
    say "DONE  $name   (skipped; completed $(cat "$marker"))"
    cp "$log" "$REPORT/logs/${name}.log" 2>/dev/null
    return
  fi

  echo
  echo "==== [$STEP_N] $name  ($(date +%H:%M:%S)) ===="
  { echo "COMMAND: $*"; echo "STARTED: $(date)"; echo; } > "$log"
  # tee so progress bars are visible live AND captured in the log
  # stdbuf keeps any non-Python child line-buffered as well; harmless if absent
  if "$@" 2>&1 | tee -a "$log"; then
    local rc=${PIPESTATUS[0]}
  else
    local rc=${PIPESTATUS[0]}
  fi
  if [ "${rc:-1}" -eq 0 ]; then
    date > "$marker"
    say "PASS  $name"
  else
    say "FAIL  $name   (exit $rc; see logs/${name}.log)"
    echo "      last lines:" >> "$SUMMARY"
    tail -n 20 "$log" | sed 's/^/      /' >> "$SUMMARY"
  fi
  cp "$log" "$REPORT/logs/${name}.log" 2>/dev/null
}

find_ckpt () {
  local ds="$1" given="$2"
  if [ -n "$given" ]; then echo "$given"; return; fi
  # Prefer the seed-1 bridge checkpoint of the configured fusion. A plain
  # alphabetical pick would return ${ds}_cat_n0_* (no bridge nodes) first.
  for f in Models/"${ds}"_"${FUSION}"_n64_s1_*.pkl Models/"${ds}"_"${FUSION}"_n64_s*_*.pkl; do
    [ -f "$f" ] && { echo "$f"; return; }
  done
  for f in Models/*"${ds}"*.pkl; do
    case "$f" in *_n0_*) continue;; esac
    [ -f "$f" ] && { echo "$f"; return; }
  done
}

# ========== 0. are the pickles the right vintage? ==========
run "A0_check_preprocessed" python check_preprocessed.py

# ========== A. dataset statistics and Fig. 2 (no model needed) ==========
for DS in gao human celegans; do
  PKL="preprocessed/preprocessed_${DS}_withbitinfo.pkl"
  if [ -f "$PKL" ]; then
    run "A_stats_${DS}" python dataset_stats.py --dataset "$DS" --preprocessed "$PKL" --plot
  else
    say "SKIP  A_stats_${DS}   (missing $PKL)"
  fi
done

# ========== B. per-dataset analyses that need a checkpoint ==========
for DS in gao human celegans; do
  PKL="preprocessed/preprocessed_${DS}_withbitinfo.pkl"
  case "$DS" in
    gao)      CK=$(find_ckpt gao "$CKPT_GAO");;
    human)    CK=$(find_ckpt human "$CKPT_HUMAN");;
    celegans) CK=$(find_ckpt celegans "$CKPT_CELEGANS");;
  esac
  if [ ! -f "$PKL" ] || [ -z "${CK:-}" ] || [ ! -f "$CK" ]; then
    say "SKIP  all ${DS} model analyses   (pickle or checkpoint not found; CK='${CK:-}')"
    continue
  fi
  say "using ${DS} checkpoint: $CK"
  C=(--dataset "$DS" --preprocessed "$PKL" --checkpoint "$CK" --fusion "$FUSION")

  run "B_eval_${DS}"        python main.py eval "${C[@]}"
  run "B_fig4_bridge_${DS}" python run_xai.py "${C[@]}" --analysis bridge --no-metrics
  run "B_fig5_edge_${DS}"   python run_xai.py "${C[@]}" --analysis gcn-edge \
                              --sample-size "$SAMPLE" --edge-topk 8 16 32 64 --no-metrics
  run "B_fig6_gcnout_${DS}" python run_xai.py "${C[@]}" --analysis gcn-output \
                              --sample-size "$SAMPLE" --runs "$RUNS" --no-metrics
  run "B_fig7_gcnin_${DS}"  python run_xai.py "${C[@]}" --analysis gcn-input \
                              --sample-size "$SAMPLE" --runs "$RUNS" --no-metrics
  run "B_tab4_kmer_${DS}"   python run_xai.py "${C[@]}" --analysis raw --feature aminoCtr \
                              --sample-size "$SAMPLE" --runs "$RUNS" --no-metrics
  run "B_tab4_fin_${DS}"    python run_xai.py "${C[@]}" --analysis raw --feature atomFin \
                              --sample-size "$SAMPLE" --runs "$RUNS" --no-metrics
  run "B_tab4_aa_${DS}"     python run_xai.py "${C[@]}" --analysis protein-emb \
                              --sample-size "$SAMPLE" --runs "$RUNS" --no-metrics
  run "B_tab4_atomfea_${DS}" python run_xai.py "${C[@]}" --analysis atom-fea \
                              --sample-size "$SAMPLE" --runs "$RUNS" --no-metrics
  run "C_consensusval_aminoCtr_${DS}" python consensus_validation.py "${C[@]}" \
                              --feature aminoCtr --sample-size "$SAMPLE" --runs "$RUNS" \
                              --topk 10 25 50 100 --n-random 20
  run "C_consensusval_atomFin_${DS}"  python consensus_validation.py "${C[@]}" \
                              --feature atomFin --sample-size "$SAMPLE" --runs "$RUNS" \
                              --topk 10 25 50 100 --n-random 20
  run "D_atomfin_export_${DS}" python export_atomfin_per_molecule.py "${C[@]}" \
                              --runs "$RUNS" --batch-size 128
done

# ========== E. fragment pipeline (needs step D output) ==========
run "E_raw_afin" python Raw_afin.py
for DS in gao human celegans; do
  J="results3/raw_substructures_${DS}.jsonl"
  PKL="preprocessed/preprocessed_${DS}_withbitinfo.pkl"
  if [ -f "$J" ]; then
    run "E_fragfreq_${DS}" python fragment_frequency.py --dataset "$DS" \
        --preprocessed "$PKL" --raw-jsonl "$J" --min-support 5 --top-k 15
    # Supplementary: same rankings with trivial one- and two-atom fragments
    # removed. Reviewer 1 major 2 asks whether C/O/N/c dominate the list only
    # because they are everywhere; this run shows the list without them.
    run "E_fragfreq_heavy3_${DS}" python fragment_frequency.py --dataset "$DS" \
        --preprocessed "$PKL" --raw-jsonl "$J" --min-support 5 --top-k 15 \
        --min-heavy-atoms 3
  else
    say "SKIP  E_fragfreq_${DS}   (missing $J)"
  fi
done

# ========== F. cross-dataset intersections (Table 4 "Top intersections") ==========
run "F_intersections" python cross_dataset_intersection.py

# ========== G. Table 2, if the four-architecture models exist ==========
if ls Models/*_mul_n64_s*.pkl >/dev/null 2>&1; then
  run "G_table2" python collect_table2.py
else
  say "SKIP  G_table2   (no four-architecture checkpoints yet; run step1_train_all.sh)"
fi

# ========== H. ORIGINAL vs MODIFIED architecture: does XAI change? ==========
# This is Reviewer 1 major 1 / Reviewer 3 major 1. It needs both a *_cat_n64_*
# and a *_mul_n64_* checkpoint per dataset, from step1_train_all.sh.
for DS in gao human celegans; do
  PKL="preprocessed/preprocessed_${DS}_withbitinfo.pkl"
  N_CAT=$(ls Models/${DS}_cat_n64_s*.pkl 2>/dev/null | wc -l)
  N_MUL=$(ls Models/${DS}_mul_n64_s*.pkl 2>/dev/null | wc -l)
  MUL=$(ls Models/${DS}_mul_n64_s1_*.pkl 2>/dev/null | head -1)
  if [ "$N_CAT" -ge 1 ] && [ "$N_MUL" -ge 1 ] && [ -f "$PKL" ]; then
    say "architecture comparison ${DS}: ${N_CAT} cat seeds, ${N_MUL} mul seeds"
    [ "$N_CAT" -lt 2 ] || [ "$N_MUL" -lt 2 ] && \
      say "      WARNING: <2 seeds for an architecture; the seed-noise baseline"
    run "H_archcompare_${DS}" python architecture_comparison.py --dataset "$DS" \
        --preprocessed "$PKL" --sample-size "$SAMPLE" --runs "$RUNS"
  else
    say "SKIP  H_archcompare_${DS}   (needs ${DS}_cat_n64_s*.pkl and ${DS}_mul_n64_s*.pkl)"
  fi

  # the reviewers also ask for the principal analyses themselves on the original
  # architecture, not only the agreement summary
  if [ -n "${MUL:-}" ] && [ -f "$PKL" ]; then
    M=(--dataset "$DS" --preprocessed "$PKL" --checkpoint "$MUL" --fusion mul)
    # Fig. 4 on the ORIGINAL architecture. The paper reports the bridge-node
    # analysis on the original fusion as the primary result, because
    # concatenation is what removes the bridge nodes' mediating role, so this
    # run is not optional.
    run "H_mul_fig4_bridge_${DS}" python run_xai.py "${M[@]}" --analysis bridge --no-metrics
    run "H_mul_fig6_gcnout_${DS}" python run_xai.py "${M[@]}" --analysis gcn-output \
        --sample-size "$SAMPLE" --runs "$RUNS" --no-metrics
    run "H_mul_fig7_gcnin_${DS}"  python run_xai.py "${M[@]}" --analysis gcn-input \
        --sample-size "$SAMPLE" --runs "$RUNS" --no-metrics
    run "H_mul_fig5_edge_${DS}"   python run_xai.py "${M[@]}" --analysis gcn-edge \
        --sample-size "$SAMPLE" --edge-topk 8 16 32 64 --no-metrics
  fi
done

# ========== collect ==========
cp -r results/*            "$REPORT/results/" 2>/dev/null
cp -r results3/*.json      "$REPORT/results/" 2>/dev/null
cp results/figures/*.png   "$REPORT/figures/" 2>/dev/null
cp results/*.png           "$REPORT/figures/" 2>/dev/null
mkdir -p "$REPORT/env"
python -m pip freeze > "$REPORT/env/pip_freeze.txt" 2>&1
ls -la Models > "$REPORT/env/models_listing.txt" 2>&1
ls -la preprocessed > "$REPORT/env/preprocessed_listing.txt" 2>&1
python - > "$REPORT/env/split_sizes.txt" 2>&1 <<'PY'
from paths import PREPROCESSED_DIR
for ds in ("gao","human","celegans"):
    p = PREPROCESSED_DIR / f"preprocessed_{ds}_withbitinfo.pkl"
    if not p.exists():
        print(f"{ds}: missing"); continue
    try:
        from utils import DataClass, DataClass_normal
        d = DataClass() if ds=="gao" else DataClass_normal()
        d.load_preprocessed(load_path=str(p))
        print(f"{ds}: train={d.trainSampleNum} valid={d.validSampleNum} test={d.testSampleNum} "
              f"kmer_vocab={'yes' if hasattr(d,'pContFeatNames') else 'NO - re-preprocess'} "
              f"bitinfo={'yes' if hasattr(d,'dFinprBitInfo') else 'no'}")
    except Exception as e:
        print(f"{ds}: ERROR {e}")
PY

# bring along every log from earlier resumed runs, not just this pass
cp "$PERSIST_LOGS"/*.log "$REPORT/logs/" 2>/dev/null
cp -r "$DONE_DIR" "$REPORT/env/done_markers" 2>/dev/null

say ""
say "---- counts ----"
say "log files:    $(ls -1 "$REPORT/logs" | wc -l)"
say "result files: $(ls -1 "$REPORT/results" 2>/dev/null | wc -l)"
say "figures:      $(ls -1 "$REPORT/figures" 2>/dev/null | wc -l)"
say "finished $(date)"

zip -qr "${REPORT}.zip" "$REPORT"
echo
echo "========================================================"
cat "$SUMMARY"
echo "========================================================"
echo "SEND ME THIS FILE:  ${REPORT}.zip"
echo
if grep -q "^FAIL" "$SUMMARY"; then
  echo "Some steps failed. Fix them, then just run this script again -"
  echo "everything that passed is marked done and will be skipped."
else
  echo "All attempted steps passed."
fi
