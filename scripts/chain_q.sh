#!/bin/bash
# 12/9 DRA improvement sweep: 3k-step variants, 200 held-out scenes each, then the 12 cases
[ -f ~/nl_final/activate.sh ] && source ~/nl_final/activate.sh  # H100 server (setup_h100.sh); elsewhere activate the environment first
cd "$(dirname "$0")/../MVSplat"
O=../outputs/nl_methods
L=../logs/chain_q.txt
: > $L
for spec in "q_R|" "q_gain|--gain" "q_sel|--sel_ce 0.01" "q_ch48|--ch 48"; do
  N=${spec%%|*}; X=${spec#*|}
  NAME=$N EXTRA="$X" bash ../scripts/run_dra.sh quick > /dev/null 2>&1
  echo "== $N ($X) done $(date +%H:%M)" >> $L
  grep -A6 "^\[image PSNR\]" $O/$N/summary.txt | grep "dra " >> $L
  grep -A4 "^\[region nlnew" $O/$N/summary.txt | grep "dra  \|dra vs" >> $L
  grep -A4 "^\[region lum" $O/$N/summary.txt | grep "dra  \|dra vs" >> $L
done
PYTHONPATH=../analysis python ../analysis/nl_dra_cases.py $O/cases_q $O/dra_R $O/q_R $O/q_gain $O/q_sel $O/q_ch48 > ../logs/cases_q.log 2>&1
tail -12 $O/cases_q/cases_summary.txt >> $L
echo "ALL DONE $(date +%H:%M)" >> $L
