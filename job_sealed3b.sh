#!/bin/bash
# Dec 27: sealed batch 3, attempt 2 (DECISIONS.md "Sealed batch 3 - attempt 1 broke"). Same recipe, loader fixed.
# No training: scores the 4 models trained and gated in attempt 1 (out_sealed3/model_C_sealc_s*.pt, gate open 0.718).
cd /root/radius/picker; O=out_sealed3b; mkdir -p $O; L=$O/run_log.txt
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
pip install -q genieclust umap-learn hdbscan einops transformers pandas psutil tqdm requests liac-arff 2>&1 | tail -1
echo "$(date) start; $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader); $(nproc) cores, $(free -g | awk '/Mem/{print $2}') GB RAM" >> $L
cp out_sealed3/model_C_sealc_s*.pt out_sealed3/results_C_sealc_s[0-9].json $O/
rm -f data/sealed32d.json
BUILD_WORKERS=$(( $(nproc) / 3 > 6 ? $(nproc) / 3 : 6 )) python make_sealed3.py > $O/build_log.txt 2>&1
echo "$(date) build: $(tail -1 $O/build_log.txt)" >> $L
grep -q "BUILD DONE" $O/build_log.txt || { echo "!! build failed" >> $L; tail -20 $O/build_log.txt >> $L; touch /root/DONE2; exit 1; }
for full in "" "--full"; do
  FINAL=1 python prt2d.py --baselines --bench data/sealed32d.json $full --out $O >> $L 2>&1
  for s in 0 1 2 3; do FINAL=1 SEED=$s python prt2d.py --model C --evalonly --abl none,wide --data v1 --tag sealc_s$s --bench data/sealed32d.json $full --out $O >> $O/stdout_seal_c_s$s.txt 2>&1 & done; wait
  FINAL=1 python prt2d.py --ablcompare --bench data/sealed32d.json $full --out $O >> $L 2>&1
done
python rivals2.py classic data/sealed32d.json $O/classic_sealed32d.json > $O/log_classic.txt 2>&1 &
python rivals2.py tabclust data/sealed32d.json $O/tab_sealed32d.json > $O/log_tab.txt 2>&1 &
python rivals2.py clusterpfn data/sealed32d.json $O/cpfn_sealed32d.json > $O/log_cpfn.txt 2>&1 &
wait; grep -h "RIVALS DONE" $O/log_*.txt >> $L
cp data/sealed32d.json $O/; rm -f $O/model_*.pt; echo "$(date) all done" >> $L; touch /root/DONE2
