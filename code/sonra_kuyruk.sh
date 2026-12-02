#!/bin/bash
# after the Ippich nominal queue: Ippich uncertainty runs
cd "$(dirname "$0")"
source ~/opt/openEMS/venv/bin/activate
while pgrep -f "[i]ppich_nominal.json" > /dev/null; do sleep 60; done
python fdtd_kuyruk.py ../sonuclar/isler/ippich_belirsizlik.json 1 2 > ../sonuclar/kosu_ippich_bel.log 2>&1
