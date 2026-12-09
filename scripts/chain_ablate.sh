#!/bin/bash
# 12/9 ablation for the report, queued after the final run: the same final recipe without the reflection geometry and
# virtual-layer candidates (feats L), 40k steps, full held-out evaluation, paired comparison dra_F - dra_FL
while ps -eo args | grep -q "[c]hain_final.sh"; do sleep 30; done
[ -f ~/nl_final/activate.sh ] && source ~/nl_final/activate.sh  # H100 server (setup_h100.sh); elsewhere activate the environment first
cd "$(dirname "$0")/../MVSplat"
O=../outputs/nl_methods
L=../logs/chain_ablate.txt
py() { python ../analysis/nl_dra.py "$@"; }
: > $L
N=dra_FL
py train $O/$N --cache $O/dra_cache_test --feats L --steps 40000 --val_every 2000 --n_val 16 \
   --mask_holes --sel_ce 0.01 --sel_bce 0 --sel_patch 15 --aug > ../logs/$N.log 2>&1
echo "== train done $(date +%H:%M)" >> $L
py eval $O/$N > ../logs/${N}_eval.log 2>&1
echo "== full eval done $(date +%H:%M)" >> $L
py compare $O/dra_F $O/$N 2>/dev/null | head -8 >> $L
py curves $O/dra_F $O/$N > /dev/null 2>&1
echo "ALL DONE $(date +%H:%M)" >> $L
