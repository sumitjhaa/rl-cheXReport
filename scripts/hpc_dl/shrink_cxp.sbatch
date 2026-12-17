#!/bin/bash
#SBATCH -J shrink-cxp
#SBATCH -p small
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH -t 2-23:00:00
#SBATCH -o /iitgn/homedirs/sumitjha/setup_logs/dl_shrink_cxp.log
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@900
# CheXpert Plus: only the 59,441 images of studies with a Findings section (~/setup_logs/cxp_keep.txt), read in byte
# ranges from the 5 Redivis zips, shrunk to 1024 px JPEG q90 into ~/data/chexpert_plus_1024/PNG/<split>/<patient>/<study>/.
# Runs on a compute node: the Mac can disconnect. Resumable; resubmits itself (at most 4 times) until every zip is done.
cd ~/CheXReport
PY=~/.conda/envs/chex/bin/python OUT=~/data/chexpert_plus_1024
SELF=~/CheXReport/shrink_cxp.sbatch
trap 'echo "$(date +%T) time limit near; resubmitting"; sbatch --export=ALL,ROUND=$((ROUND+1)) $SELF; exit 0' USR1
echo "$(date +%T) == job $SLURM_JOB_ID on $(hostname), round ${ROUND:=0}"
while read -r id name size; do
  $PY shrink_remote.py rv "$id" "$name" $OUT --workers 8 --keep ~/setup_logs/cxp_keep.txt & wait $! || echo "$(date +%T) FAIL $name (retried next round)"
done < ~/setup_logs/cxp_ids.txt
n=$(ls $OUT/.done 2>/dev/null | wc -l)
if [ "$n" -ge 5 ]; then echo "$(date +%T) ALL DONE: 5 zips, $(find $OUT -name '*.jpg' | wc -l) images, $(du -sh $OUT | cut -f1)"
elif [ "$ROUND" -lt 4 ]; then echo "$(date +%T) $n of 5 zips done; resubmitting"; sbatch --export=ALL,ROUND=$((ROUND+1)) $SELF
else echo "$(date +%T) FAIL: $n of 5 zips done after 5 rounds; look at the errors above"; fi
