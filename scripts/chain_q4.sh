#!/bin/bash
# 12/9 scaling sweep on the NL-focused setting: holes masked out of the loss, selection CE; channels 32 / 64 / 128
while pgrep -f chain_q2.sh > /dev/null; do sleep 20; done
[ -f ~/nl_final/activate.sh ] && source ~/nl_final/activate.sh  # H100 server (setup_h100.sh); elsewhere activate the environment first
cd "$(dirname "$0")/../MVSplat"
O=../outputs/nl_methods
L=../logs/chain_q4.txt
: > $L
for ch in 32 64 128; do
  N=q_B$ch
  NAME=$N EXTRA="--mask_holes --sel_ce 0.01 --sel_bce 0 --ch $ch" bash ../scripts/run_dra.sh quick > /dev/null 2>&1
  echo "== $N done $(date +%H:%M) $(grep -o '"s_per_step": [0-9.]*' ../logs/$N.log | tail -1) $(grep -o 'DRA.*parameters' ../logs/$N.log)" >> $L
  for rg in "image PSNR" "region nlcov" "region lumcov" "region restcov" "region nlnew"; do
    grep -A12 "^\[$rg" $O/$N/summary.txt | grep -m3 "^\[\|dra  \|dra vs ulr" >> $L
  done
done
PYTHONPATH=../analysis python ../analysis/nl_dra_cases.py $O/cases_q4 $O/dra_R $O/q_R $O/q_ce $O/q_B32 $O/q_B64 $O/q_B128 > ../logs/cases_q4.log 2>&1
cat $O/cases_q4/cases_summary.txt >> $L
echo "ALL DONE $(date +%H:%M)" >> $L
