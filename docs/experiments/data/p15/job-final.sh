#!/usr/bin/env bash
set -uo pipefail
P=/home/bmircevski/jobs/proposals/p15
J=$P/job-ab.sh
free -g | head -2
$J par ab-variants.txt ab-cases-par.txt 5 3
$J ser ab-variants.txt ab-cases-ser.txt 5 2
$J long ab-variants.txt ab-cases-long.txt 3 1
PROFILE=1 $J prof ab-variants.txt ab-cases-prof.txt 2 1
