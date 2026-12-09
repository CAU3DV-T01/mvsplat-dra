#!/bin/bash
[ -f ~/nl_final/activate.sh ] && source ~/nl_final/activate.sh  # H100 server (setup_h100.sh); elsewhere activate the environment first
cd "$(dirname "$0")/../MVSplat"
export PYTHONPATH=../analysis
O=../outputs/nl_methods/paper_fig
python ../analysis/nl_dra_showcase.py $O/light ../outputs/nl_methods/dra_FL --mode final --zone light --cases 11357e0934f26aed:94 088b93f15ca8745d:80 000c3ab189999a83:29 53b1b930bfa3659f:84 d02c38b38d929091:21 ab4b0f227cf2346f:7 39e5f256790c3343:19 90a62bad0442448d:33 56f35362431e18dd:126 d408756bb48232eb:153 > ../logs/paper_figs.log 2>&1
echo "== light $?" >> ../logs/paper_figs.log
python ../analysis/nl_dra_showcase.py $O/fail ../outputs/nl_methods/dra_FL --mode final --zone all --sign -1 --cases aed2be03745359e1:21 1bdf9dd7628ddb0b:103 6771a51bf0cfce7f:189 58c83d9168e3dfaf:74 >> ../logs/paper_figs.log 2>&1
echo "== fail $?" >> ../logs/paper_figs.log
