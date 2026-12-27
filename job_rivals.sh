#!/bin/bash
# Dec 27: head-to-head with TabClustPFN, Cluster-PFN, self-tuning spectral and HDBSCAN-by-DBCV (DECISIONS.md "Head-to-head").
# Only rivals run here; PRT Tree's labels are the fixed ones from out_sealed2 / out_final.
cd /root/radius/picker; O=out_rivals; mkdir -p $O; L=$O/run_log.txt
pip install -q hdbscan einops transformers pandas psutil tqdm 2>&1 | tail -1
echo "$(date) start; $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> $L
python -c "import json; json.dump(json.load(open('data/bench2d.json'))[:3], open('data/smoke_r.json', 'w'))"
for m in classic tabclust clusterpfn; do python rivals2.py $m data/smoke_r.json $O/smoke_$m.json > $O/smoke_$m.txt 2>&1 && grep -q "RIVALS DONE" $O/smoke_$m.txt || { echo "!! smoke $m failed" >> $L; tail -30 $O/smoke_$m.txt >> $L; touch /root/DONE2; exit 1; }; done
echo "$(date) smoke passed" >> $L
for b in sealed2d bench2d lockbox2d; do
  python rivals2.py classic data/$b.json $O/classic_$b.json > $O/log_classic_$b.txt 2>&1 &
  python rivals2.py tabclust data/$b.json $O/tab_$b.json > $O/log_tab_$b.txt 2>&1 &
  python rivals2.py clusterpfn data/$b.json $O/cpfn_$b.json > $O/log_cpfn_$b.txt 2>&1 &
done
wait
grep -h "RIVALS DONE" $O/log_*.txt >> $L; grep -L "RIVALS DONE" $O/log_*.txt | while read f; do echo "!! $f" >> $L; tail -15 $f >> $L; done
echo "$(date) all done" >> $L; touch /root/DONE2
