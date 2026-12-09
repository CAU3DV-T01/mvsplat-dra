#!/bin/bash
# 12/9 stronger selection supervision (3k steps, ch 32, holes masked): CE weight 0.03; CE labels from 15 x 15 windows
while ps -eo args | grep -q "[c]hain_q5.sh"; do sleep 30; done
[ -f ~/nl_final/activate.sh ] && source ~/nl_final/activate.sh  # H100 server (setup_h100.sh); elsewhere activate the environment first
cd "$(dirname "$0")/../MVSplat"
O=../outputs/nl_methods
L=../logs/chain_q6.txt
: > $L
for spec in "q_ce03|--sel_ce 0.03" "q_cep15|--sel_ce 0.01 --sel_patch 15"; do
  N=${spec%%|*}; X=${spec#*|}
  NAME=$N EXTRA="--mask_holes --sel_bce 0 $X" bash ../scripts/run_dra.sh quick > /dev/null 2>&1
  echo "== $N ($X) done $(date +%H:%M)" >> $L
  python ../analysis/nl_dra.py compare $O/$N $O/q_B32 2>/dev/null | head -8 >> $L
done
echo "ALL DONE $(date +%H:%M)" >> $L
