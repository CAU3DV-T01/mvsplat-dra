#!/bin/bash
[ -f ~/nl_final/activate.sh ] && source ~/nl_final/activate.sh  # H100 server (setup_h100.sh); elsewhere activate the environment first
cd "$(dirname "$0")/../MVSplat"
export PYTHONPATH=../analysis
O=../outputs/nl_methods/showcase_light_final
run() { python ../analysis/nl_dra_showcase.py $O/$1 ../outputs/nl_methods/dra_FL --mode final --zone light --cases "${@:2}" >> ../logs/showcase_light_final.log 2>&1; echo "== $1 $?" >> ../logs/showcase_light_final.log; }
: > ../logs/showcase_light_final.log
run A_glossy_highlight 56f35362431e18dd:126 83177c0ce1d7daf9:121 11357e0934f26aed:94 39e5f256790c3343:19 9634f21a9a41a049:13 b91f98631686d65f:15 000c3ab189999a83:29 db20667ce37a6393:65 14f477e7d5af5b91:70 d5c6ad22b14eccef:65
run B_metal 088b93f15ca8745d:80 ae38058a530efbc3:125
run C_light_fixture 20100b779d28b6d5:70 d02c38b38d929091:21 145708c0216a06a7:32 d408756bb48232eb:153 53b1b930bfa3659f:84 2c596a5abfd67267:27
run D_backlit_window 90a62bad0442448d:33 7feedcffcc9e8353:117 f4b6ecb7168d0937:7 64eaccc023c24217:19 455964aa4ead1e2f:15 6a3fc7c0aee227b9:42 5a55518f5e8c384d:30 2bec33eeeab0bb9d:9 7d5bbbfe59fb6d85:27 0a6680fe6e8e09d7:45 b62fcc6856e45647:105 ab4b0f227cf2346f:7 1f7770ac5cbb41eb:18 778f2c1ef2ca8179:151
run E_saturated 62938f4659a1ff2d:49 c69e2cde0ecc2e9b:50 2af206730de6f439:33
echo ALLDONE >> ../logs/showcase_light_final.log
