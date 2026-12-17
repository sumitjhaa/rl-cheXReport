#!/bin/bash
#SBATCH -J shrink-fora
#SBATCH -p small
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH -t 2-23:00:00
#SBATCH -o /iitgn/homedirs/sumitjha/setup_logs/dl_shrink_fora.log
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@900
# FORA: all 392 image zips, read in byte ranges, shrunk to 1024 px JPEG q90 into ~/data/fora_1024/<study>/<image>.jpg.
# Runs on a compute node: the Mac can disconnect. Resumable; resubmits itself (at most 4 times) until every zip is done.
cd ~/CheXReport
PY=~/.conda/envs/chex/bin/python OUT=~/data/fora_1024
SELF=~/CheXReport/shrink_fora.sbatch
trap 'echo "$(date +%T) time limit near; resubmitting"; sbatch --export=ALL,ROUND=$((ROUND+1)) $SELF; exit 0' USR1
echo "$(date +%T) == job $SLURM_JOB_ID on $(hostname), round ${ROUND:=0}"
for b in $(seq -w 0 97); do for k in 0 1 2 3; do
  $PY shrink_remote.py hf Forithmus/FORA images/batch$b/batch${b}_part$k.zip $OUT --workers 8 \
      --windows ~/data/fora/metadata/batch${b}_metadata.csv & wait $! || echo "$(date +%T) FAIL batch$b part$k (retried next round)"
done; done
n=$(ls $OUT/.done 2>/dev/null | wc -l)
if [ "$n" -ge 392 ]; then echo "$(date +%T) ALL DONE: 392 zips, $(du -sh $OUT | cut -f1)"
elif [ "$ROUND" -lt 4 ]; then echo "$(date +%T) $n of 392 zips done; resubmitting"; sbatch --export=ALL,ROUND=$((ROUND+1)) $SELF
else echo "$(date +%T) FAIL: $n of 392 zips done after 5 rounds; look at the errors above"; fi
