#!/bin/bash
# Dec 27: sealed batch 3 (rules: DECISIONS.md "Sealed batch 3"). UMAP maps of untouched OpenML data + real 2-D OpenML data.
# Builds the batch while the frozen C (none,wide, v1, 100 min, seeds 0-3) trains; gate on dev; then scored once.
cd /root/radius/picker; O=out_sealed3; mkdir -p $O; L=$O/run_log.txt
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
pip install -q genieclust umap-learn hdbscan einops transformers pandas psutil tqdm requests 2>&1 | tail -1
echo "$(date) start; $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)" >> $L
python prt2d.py --model C --smoke --abl none,wide --data v1 --tag sc_s0 --out $O/smoke > $O/smoke.txt 2>&1 && grep -q "DONE" $O/smoke.txt || { echo "!! smoke C failed" >> $L; tail -20 $O/smoke.txt >> $L; touch /root/DONE2; exit 1; }
echo "$(date) smoke passed" >> $L
( python make_sealed3.py > $O/build_log.txt 2>&1; echo "$(date) build: $(tail -1 $O/build_log.txt)" >> $L ) &
python prt2d.py --baselines --out $O >> $L 2>&1 &
C=$(python -c 'import prt2d; print(prt2d.cores())'); export WORKERS=$(( (C - 14) / 4 > 3 ? (C - 14) / 4 : 3 ))
for s in 0 1 2 3; do SEED=$s python prt2d.py --model C --minutes 100 --abl none,wide --data v1 --tag sealc_s$s --out $O > $O/stdout_c_s$s.txt 2>&1 & done
wait
grep -h "TEST\|chosen on val" $O/log_*.txt >> $L
python prt2d.py --ablcompare --out $O >> $L 2>&1
GATE=$(python - <<'PY'
import json, glob, numpy as np
B = {r["name"]: r for r in json.load(open("out_sealed3/baselines.json"))}
R = [json.load(open(f)) for f in sorted(glob.glob("out_sealed3/results_C_sealc_s[0-9].json"))]; n = [p["name"] for p in R[0]["per_set"]]
c = np.mean([[{p["name"]: p["ari"] for p in r["per_set"]}[k] for k in n] for r in R], 0)
km, ge = np.mean([B[k]["ari_kmsil60"] for k in n]), np.mean([B[k]["ari_geniesil"] for k in n])
print(f"{'open' if c.mean() > max(km, ge) else 'sealed'} | C {c.mean():.3f} ({len(R)} seeds) vs k-means+sil {km:.3f}, Genie+sil {ge:.3f} on the 143 dev sets")
PY
)
echo "$(date) gate: $GATE" >> $L
if [[ $GATE == open* ]] && grep -q "BUILD DONE" $O/build_log.txt; then
  for full in "" "--full"; do
    FINAL=1 python prt2d.py --baselines --bench data/sealed32d.json $full --out $O >> $L 2>&1
    for s in 0 1 2 3; do FINAL=1 SEED=$s python prt2d.py --model C --evalonly --abl none,wide --data v1 --tag sealc_s$s --bench data/sealed32d.json $full --out $O >> $O/stdout_seal_c_s$s.txt 2>&1 & done; wait
    FINAL=1 python prt2d.py --ablcompare --bench data/sealed32d.json $full --out $O >> $L 2>&1
  done
  python rivals2.py classic data/sealed32d.json $O/classic_sealed32d.json > $O/log_classic.txt 2>&1 &
  python rivals2.py tabclust data/sealed32d.json $O/tab_sealed32d.json > $O/log_tab.txt 2>&1 &
  python rivals2.py clusterpfn data/sealed32d.json $O/cpfn_sealed32d.json > $O/log_cpfn.txt 2>&1 &
  wait; grep -h "RIVALS DONE" $O/log_*.txt >> $L
fi
cp data/sealed32d.json $O/ 2>/dev/null; rm -rf $O/smoke; echo "$(date) all done" >> $L; touch /root/DONE2
