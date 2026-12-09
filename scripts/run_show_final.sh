#!/bin/bash
[ -f ~/nl_final/activate.sh ] && source ~/nl_final/activate.sh  # H100 server (setup_h100.sh); elsewhere activate the environment first
cd "$(dirname "$0")/../MVSplat"
export PYTHONPATH=../analysis
python ../analysis/nl_dra_showcase.py ../outputs/nl_methods/showcase_final ../outputs/nl_methods/dra_FL --mode final --cases 53b1b930bfa3659f:84 44be029ec85609c5:74 ab4b0f227cf2346f:7 39e5f256790c3343:19 b62fcc6856e45647:105 9634f21a9a41a049:13 > ../logs/showcase_final.log 2>&1
echo EXIT $? >> ../logs/showcase_final.log
