#!/bin/bash
# Dec 27: extra K-free rivals (DECISIONS.md "Extra rivals"). CPU only; PRT Tree's labels are the fixed ones already on the Mac.
cd /root/radius/picker; O=out_rivals3; mkdir -p $O; L=$O/run_log.txt
pip install -q genieclust 2>&1 | tail -1
echo "$(date) start; $(nproc) cores" >> $L
export OMP_NUM_THREADS=4
python -c "import json; json.dump(json.load(open('data/bench2d.json'))[:3], open('data/smoke_r3.json', 'w'))"
python rivals3.py data/smoke_r3.json $O/smoke.json > $O/smoke.txt 2>&1 && grep -q "RIVALS3 DONE" $O/smoke.txt || { echo "!! smoke failed" >> $L; tail -30 $O/smoke.txt >> $L; touch /root/DONE2; exit 1; }
echo "$(date) smoke passed: $(tail -1 $O/smoke.txt | cut -c1-300)" >> $L
# dev split into 8 chunks for speed, others whole
python - <<'PY'
import json; d = json.load(open("data/bench2d.json"))
for i in range(8): json.dump(d[i::8], open(f"data/dev_r3_{i}.json", "w"))
PY
for i in 0 1 2 3 4 5 6 7; do python rivals3.py data/dev_r3_$i.json $O/dev_$i.json > $O/log_dev_$i.txt 2>&1 & done
for b in sealed2d sealed32d lockbox2d; do python rivals3.py data/$b.json $O/$b.json > $O/log_$b.txt 2>&1 & done
wait
grep -h "RIVALS3 DONE" $O/log_*.txt | cut -c1-120 >> $L; grep -L "RIVALS3 DONE" $O/log_*.txt | while read f; do echo "!! $f" >> $L; tail -15 $f >> $L; done
echo "$(date) all done" >> $L; touch /root/DONE2
