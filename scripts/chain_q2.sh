#!/bin/bash
# 12/9 DRA improvement sweep: 3k-step variants, 200 held-out scenes each, then the 12 cases
[ -f ~/nl_final/activate.sh ] && source ~/nl_final/activate.sh  # H100 server (setup_h100.sh); elsewhere activate the environment first
cd "$(dirname "$0")/../MVSplat"
O=../outputs/nl_methods
L=../logs/chain_q2.txt
: > $L
for spec in "q_ce|--sel_ce 0.01 --sel_bce 0" "q_deep|--deep"; do
  N=${spec%%|*}; X=${spec#*|}
  NAME=$N EXTRA="$X" bash ../scripts/run_dra.sh quick > /dev/null 2>&1
  echo "== $N ($X) done $(date +%H:%M)" >> $L
  grep -A6 "^\[image PSNR\]" $O/$N/summary.txt | grep "dra " >> $L
  grep -A4 "^\[region nlnew" $O/$N/summary.txt | grep "dra  \|dra vs" >> $L
  grep -A4 "^\[region lum" $O/$N/summary.txt | grep "dra  \|dra vs" >> $L
done
PYTHONPATH=../analysis python ../analysis/nl_dra_cases.py $O/cases_q2 $O/dra_R $O/q_R $O/q_ce $O/q_deep > ../logs/cases_q2.log 2>&1
tail -12 $O/cases_q2/cases_summary.txt >> $L
echo "ALL DONE $(date +%H:%M)" >> $L
for r in q_sel q_ce q_deep q_gain q_ch48; do python ../analysis/nl_dra.py compare $O/$r $O/q_R 2>/dev/null | head -8 >> ../logs/chain_q2_compare.txt; done
