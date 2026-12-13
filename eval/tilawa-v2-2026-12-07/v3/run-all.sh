#!/bin/zsh
cd ~/quran-word-align-v3/tilawa-v3-eval
while pgrep -f regen.py >/dev/null; do sleep 30; done
mkdir -p out
node run-tilawa.mjs lite planted.jsonl out/p > out/plite.log 2>&1 &
node run-tilawa.mjs full planted.jsonl out/p > out/pfull.log 2>&1 &
wait
node run-tilawa.mjs lite items.jsonl out/ > out/lite.log 2>&1 &
node run-tilawa.mjs full items.jsonl out/ > out/full.log 2>&1 &
wait
echo ALLDONE
