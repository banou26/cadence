#!/usr/bin/env bash
# Usage (holding one heavy slot: work/bin/heavy bash tests/reference/matting/rebuild.sh <candidate dir>): the candidate's
# masks as labels (value 1), one layer extracted by tests/reference/extract-layer.ts over frames 5 to 116 and rebuilt
# from the files alone by tests/pixel-recompose.ts, as the framed track's final.sh does. Log: <candidate dir>.rebuild.log.
# RUN_LABEL (matting) names the run folder.
cd /home/banou/dev/cadence
dir=$1; log=$dir.rebuild.log; start=$(date +%s)
echo "rebuild $dir" > $log
node --import tsx work/reference/market-pan/novel/wildcard/tools/tolabels.mts $dir $dir-labels >> $log 2>&1
HOLDOUT=0 RUN_LABEL=${RUN_LABEL:-matting} /usr/bin/env time -v node --import tsx tests/reference/extract-layer.ts $dir-labels 1 5 116 >> $log 2>&1
echo "extract exit $? after $(( $(date +%s) - start )) s" >> $log
out=$(grep -m1 '^writing to ' $log | sed 's/^writing to //')
VIEW=40,70,90 node --import tsx tests/pixel-recompose.ts market-pan "$out" >> $log 2>&1
echo "recompose exit $? after $(( $(date +%s) - start )) s, run $out" >> $log
