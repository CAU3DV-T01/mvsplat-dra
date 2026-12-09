#!/bin/bash
# 12/9 final DRA (report numbers): ch 32, holes masked in the loss, selection CE (15 x 15 labels), swap + mirror
# augmentation, 40k steps; full held-out evaluation (1,220 scenes), paired comparison with the morning model dra_R,
# the 12 team cases (panels + fixed-rule NL zoom crops), timing profile, fixed-rule held-out panels
[ -f ~/nl_final/activate.sh ] && source ~/nl_final/activate.sh  # H100 server (setup_h100.sh); elsewhere activate the environment first
cd "$(dirname "$0")/../MVSplat"
O=../outputs/nl_methods
L=../logs/chain_final.txt
py() { python ../analysis/nl_dra.py "$@"; }
: > $L
N=dra_F
py train $O/$N --cache $O/dra_cache_test --feats R --steps 40000 --val_every 2000 --n_val 16 \
   --mask_holes --sel_ce 0.01 --sel_bce 0 --sel_patch 15 --aug > ../logs/$N.log 2>&1
echo "== train done $(date +%H:%M)" >> $L
grep "\"step\"" ../logs/$N.log | python3 -c "
import sys, json
xs = [json.loads(l) for l in sys.stdin]
print('val dra-ulr: ' + ' '.join('%dk:%+.3f' % (r['step'] // 1000, r['val_dra'] - r['val_ulr']) for r in xs if r['step'] % 4000 == 0))" >> $L
py eval $O/$N > ../logs/${N}_eval.log 2>&1
echo "== full eval done $(date +%H:%M)" >> $L
for rg in "image PSNR" "image LPIPS" "region nlcov" "region lumcov" "region restcov" "region nlnew"; do
  grep -A12 "^\[$rg" $O/$N/summary.txt | grep -m4 "^\[\|dra  \|dra vs ulr\|ulr  " >> $L
done
py compare $O/$N $O/dra_R 2>/dev/null | head -8 >> $L
PYTHONPATH=../analysis python ../analysis/nl_dra_cases.py $O/cases_final $O/dra_R $O/$N > ../logs/cases_final.log 2>&1
cat $O/cases_final/cases_summary.txt >> $L
py profile $O/$N > /dev/null 2>&1; cat $O/$N/profile.txt >> $L
py panels $O/$N > /dev/null 2>&1
echo "ALL DONE $(date +%H:%M)" >> $L
