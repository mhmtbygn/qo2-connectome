#!/bin/bash
set -eu
. ./env.sh
case "${1:-smoke}" in
 smoke) python -m unittest; python predict.py CCO ;;
 pilot) python engine.py 10; python -m unittest ;;
 operators|full)
 if [ "$1" = full ]; then
 python fetch.py
 python data.py upload
 python lite.py upload
 python extra.py upload
 else
 python -c "from engine import *; Path('cache').mkdir(exist_ok=True); list(map(reference,json.load(open('extra.json'))))"
 fi
 python engine.py 700
 for name in model timing sector follow verify sector_verify calibration attribution audit figures diagnostic_plots; do python "$name.py"; done
 python check_results.py
 if [ "$1" = full ]; then python validate9.py upload; fi ;;
 *) exit 1 ;;
esac
