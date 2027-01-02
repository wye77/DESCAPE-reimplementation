#!/bin/bash
# PAID. TruthfulQA+FreshQA and FActScore side by side. Combined hard limit $2.50. Safe to rerun: it resumes.
cd "$(dirname "$0")/.." || exit 1
umask 077
[ -n "$OPENAI_API_KEY" ] || { echo "OPENAI_API_KEY is not set in this terminal."; exit 1; }
PY=outputs/task10/venv/bin/python
LOG=outputs/beta0_eval01/logs
mkdir -p "$LOG"
STAMP=$(date +%Y%m%d-%H%M%S)
"$PY" -u -B -m bench_beta0.run qa --paid > "$LOG/qa-$STAMP.log" 2>&1 & A=$!
"$PY" -u -B -m bench_beta0.run facts --paid --workers 4 > "$LOG/facts-$STAMP.log" 2>&1 & B=$!
trap 'echo "Stopping. Rerun the same command to resume."; kill $A $B 2>/dev/null; wait; exit 130' INT TERM
echo "Running. Logs: $LOG/*-$STAMP.log"
wait $A; X=$?; echo "TruthfulQA+FreshQA finished with code $X"; tail -n 4 "$LOG/qa-$STAMP.log"
wait $B; Y=$?; echo "FActScore finished with code $Y"; tail -n 2 "$LOG/facts-$STAMP.log"
[ $X -eq 0 ] && [ $Y -eq 0 ] && echo "ALL DONE" || { echo "INCOMPLETE. Nothing is lost. Check the last lines above, then rerun the same command to resume."; exit 1; }
