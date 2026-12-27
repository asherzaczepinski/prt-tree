#!/bin/bash
# Dec 27: sealed batch 2 for Model C (rules: DECISIONS.md "Sealed batch 2"). 30 two-D sets never scored in this project.
#   C  = --model C --abl none,wide --data v1, 100 min, seeds 0-3 (the frozen version)
#   B  = stripped B (the lockbox-1 winner), seeds 0-2, as a secondary comparison
# Gate (checked here): C's 4-seed dev mean beats k-means + silhouette and Genie + silhouette on the 143 dev sets.
# Only then: rivals, C and B are scored once on data/sealed2d.json (260 points, then up to 5,000).
cd /root/radius/picker; O=out_sealed2; mkdir -p $O; L=$O/run_log.txt; BF=nosit,nodens,nodir,noedge
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
pip install -q genieclust 2>&1 | tail -1
echo "$(date) start; $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader); cores $(python -c 'import prt2d; print(prt2d.cores())'); sealed sha $(python -c "import hashlib; print(hashlib.sha256(open('data/sealed2d.json').read().encode()).hexdigest()[:16])")" >> $L
python prt2d.py --model C --smoke --abl none,wide --data v1 --tag sc_s0 --out $O/smoke > $O/smoke.txt 2>&1 && grep -q "DONE" $O/smoke.txt || { echo "!! smoke C failed" >> $L; tail -20 $O/smoke.txt >> $L; touch /root/DONE2; exit 1; }
python prt2d.py --model B --smoke --abl $BF --tag sb_s0 --out $O/smoke >> $O/smoke.txt 2>&1 || { echo "!! smoke B failed" >> $L; tail -20 $O/smoke.txt >> $L; touch /root/DONE2; exit 1; }
python -c "
import json, numpy as np; B = json.load(open('data/bench2d.json'))[:5]; r = np.random.default_rng(0)
json.dump([dict(name=b['name'], P=(np.repeat(np.array(b['P']), 3, 0) + r.normal(0, .003, (3 * len(b['P']), 2))).tolist(), L=np.repeat(b['L'], 3).tolist()) for b in B], open('data/smokebig2d.json', 'w'))"
for f in "--baselines" "--model C --evalonly --abl none,wide --data v1 --tag sc_s0" "--ablcompare"; do python prt2d.py --smoke $f --bench data/smokebig2d.json --out $O/smoke >> $O/smoke.txt 2>&1 || { echo "!! big-set smoke failed: $f" >> $L; tail -20 $O/smoke.txt >> $L; touch /root/DONE2; exit 1; }; done
echo "$(date) smoke passed" >> $L
python prt2d.py --baselines --out $O >> $L 2>&1 &
C=$(python -c 'import prt2d; print(prt2d.cores())'); export WORKERS=$(( (C - 10) / 8 > 3 ? (C - 10) / 8 : 3 ))
for s in 0 1 2 3; do SEED=$s python prt2d.py --model C --minutes 100 --abl none,wide --data v1 --tag sealc_s$s --out $O > $O/stdout_c_s$s.txt 2>&1 & done
for s in 0 1 2; do SEED=$s python prt2d.py --model B --minutes 100 --abl $BF --tag sealb_s$s --out $O > $O/stdout_b_s$s.txt 2>&1 & done
( while pgrep -f "prt2d.py --model" > /dev/null; do echo "$(date +%H:%M) gpu $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)" >> $O/gpu_log.txt; sleep 300; done ) &
wait
grep -h "TEST\|chosen on val" $O/log_*.txt >> $L
python prt2d.py --ablcompare --out $O >> $L 2>&1
GATE=$(python - <<'PY'
import json, glob, numpy as np
B = {r["name"]: r for r in json.load(open("out_sealed2/baselines.json"))}
R = [json.load(open(f)) for f in sorted(glob.glob("out_sealed2/results_C_sealc_s[0-9].json"))]; n = [p["name"] for p in R[0]["per_set"]]
c = np.mean([[{p["name"]: p["ari"] for p in r["per_set"]}[k] for k in n] for r in R], 0)
km, ge = np.mean([B[k]["ari_kmsil60"] for k in n]), np.mean([B[k]["ari_geniesil"] for k in n])
print(f"{'open' if c.mean() > max(km, ge) else 'sealed'} | C {c.mean():.3f} ({len(R)} seeds) vs k-means+sil {km:.3f}, Genie+sil {ge:.3f} on the 143 dev sets")
PY
)
echo "$(date) gate: $GATE" >> $L
if [[ $GATE == open* ]]; then
  for full in "" "--full"; do
    FINAL=1 python prt2d.py --baselines --bench data/sealed2d.json $full --out $O >> $L 2>&1
    for s in 0 1 2 3; do FINAL=1 SEED=$s python prt2d.py --model C --evalonly --abl none,wide --data v1 --tag sealc_s$s --bench data/sealed2d.json $full --out $O >> $O/stdout_seal_c_s$s.txt 2>&1 & done
    for s in 0 1 2; do FINAL=1 SEED=$s python prt2d.py --model B --evalonly --abl $BF --tag sealb_s$s --bench data/sealed2d.json $full --out $O >> $O/stdout_seal_b_s$s.txt 2>&1 & done; wait
    FINAL=1 python prt2d.py --ablcompare --bench data/sealed2d.json $full --out $O >> $L 2>&1
  done
fi
rm -rf $O/smoke; touch /root/DONE2
