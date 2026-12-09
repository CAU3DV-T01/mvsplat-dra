#!/bin/bash
# 12/9: pull-push hole-fill candidate (feats P); waits for sweep 2
while pgrep -f chain_q2.sh > /dev/null; do sleep 20; done
[ -f ~/nl_final/activate.sh ] && source ~/nl_final/activate.sh  # H100 server (setup_h100.sh); elsewhere activate the environment first
cd "$(dirname "$0")/../MVSplat"
O=../outputs/nl_methods
L=../logs/chain_q3.txt
: > $L
NAME=q_P FEATS=P bash ../scripts/run_dra.sh quick > /dev/null 2>&1
echo "== q_P done $(date +%H:%M)" >> $L
grep -A9 "^\[image PSNR\]" $O/q_P/summary.txt >> $L
grep -A9 "^\[image LPIPS" $O/q_P/summary.txt >> $L
python ../analysis/nl_dra.py compare $O/q_P $O/q_R 2>/dev/null | head -8 >> $L
PYTHONPATH=../analysis python ../analysis/nl_dra_cases.py $O/cases_q3 $O/dra_R $O/q_R $O/q_ce $O/q_P > ../logs/cases_q3.log 2>&1
cat $O/cases_q3/cases_summary.txt >> $L
echo "ALL DONE $(date +%H:%M)" >> $L
