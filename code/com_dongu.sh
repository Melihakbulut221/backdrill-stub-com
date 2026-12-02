#!/bin/bash
# Run COM jobs as their via files appear (host Mac). Stops when all lists are done.
cd "$(dirname "$0")"
PY=../../scholar_makale/araclar/.venv/bin/python
while true; do
  for L in com_ana com_tf com_izgara; do $PY com_is.py ../sonuclar/isler/$L.json 3; done
  n=$(ls ../sonuclar/com/*.json 2>/dev/null | grep -v test_ | wc -l)
  echo "$(date +%H:%M) com done: $n / 60"
  [ "$n" -ge 60 ] && break
  sleep 300
done
