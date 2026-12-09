#!/bin/bash
# 12/9 scaling with a longer budget: ch 32 vs ch 64, 20k steps, NL-focused setting (holes masked, selection CE)
[ -f ~/nl_final/activate.sh ] && source ~/nl_final/activate.sh  # H100 server (setup_h100.sh); elsewhere activate the environment first
cd "$(dirname "$0")/../MVSplat"
O=../outputs/nl_methods
L=../logs/chain_q5.txt
: > $L
for ch in 32 64; do
  N=L_B$ch
  NAME=$N QSTEPS=20000 EXTRA="--mask_holes --sel_ce 0.01 --sel_bce 0 --ch $ch" bash ../scripts/run_dra.sh quick > /dev/null 2>&1
  echo "== $N done $(date +%H:%M) $(grep -o '"s_per_step": [0-9.]*' ../logs/$N.log | tail -1)" >> $L
  for rg in "image PSNR" "region nlcov" "region lumcov" "region restcov" "region nlnew"; do
    grep -A12 "^\[$rg" $O/$N/summary.txt | grep -m3 "^\[\|dra  \|dra vs ulr" >> $L
  done
done
PYTHONPATH=../analysis python ../analysis/nl_dra_cases.py $O/cases_q5 $O/dra_R $O/q_B32 $O/L_B32 $O/L_B64 > ../logs/cases_q5.log 2>&1
cat $O/cases_q5/cases_summary.txt >> $L
python ../analysis/nl_dra.py compare $O/L_B64 $O/L_B32 2>/dev/null | head -8 >> $L
echo "ALL DONE $(date +%H:%M)" >> $L
