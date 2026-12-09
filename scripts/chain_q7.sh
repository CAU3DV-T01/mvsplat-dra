#!/bin/bash
# 12/9 data augmentation (context swap + scene mirroring) at 20k steps vs L_B32 (same steps, no augmentation)
[ -f ~/nl_final/activate.sh ] && source ~/nl_final/activate.sh  # H100 server (setup_h100.sh); elsewhere activate the environment first
cd "$(dirname "$0")/../MVSplat"
O=../outputs/nl_methods
L=../logs/chain_q7.txt
: > $L
N=L_A32
NAME=$N QSTEPS=20000 EXTRA="--mask_holes --sel_ce 0.01 --sel_bce 0 --sel_patch 15 --aug" bash ../scripts/run_dra.sh quick > /dev/null 2>&1
echo "== $N done $(date +%H:%M)" >> $L
for rg in "image PSNR" "region nlcov" "region lumcov" "region nlnew"; do
  grep -A12 "^\[$rg" $O/$N/summary.txt | grep -m3 "^\[\|dra  \|dra vs ulr" >> $L
done
python ../analysis/nl_dra.py compare $O/L_A32 $O/L_B32 2>/dev/null | head -8 >> $L
grep "\"step\"" ../logs/$N.log | python3 -c "
import sys, json
xs = [json.loads(l) for l in sys.stdin]
print('val dra-ulr: ' + ' '.join('%dk:%+.3f' % (r['step'] // 1000, r['val_dra'] - r['val_ulr']) for r in xs if r['step'] % 2000 == 0))" >> $L
echo "ALL DONE $(date +%H:%M)" >> $L
