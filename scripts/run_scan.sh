#!/bin/bash
[ -f ~/nl_final/activate.sh ] && source ~/nl_final/activate.sh  # H100 server (setup_h100.sh); elsewhere activate the environment first
cd "$(dirname "$0")/../MVSplat"
export PYTHONPATH=../analysis
python ../analysis/nl_dra_showcase.py ../outputs/nl_methods/showcase_light ../outputs/nl_methods/dra_FL --mode scan --zone light > ../logs/showcase_scan.log 2>&1
echo EXIT $? >> ../logs/showcase_scan.log
