#!/bin/bash
#SBATCH --job-name=bev_instance_tracking
#SBATCH --time=24:00:00
#SBATCH --account=cs-503
#SBATCH --qos=cs-503
#SBATCH --gres=gpu:2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=/home/bourgois/Project/BEVFormer/slurm_logs/%x_%j.out
#SBATCH --error=/home/bourgois/Project/BEVFormer/slurm_logs/%x_%j.err

WANDB_KEY=$1

set -x
export MASTER_PORT=25679
export MASTER_ADDR=$(hostname)
export NCCL_DEBUG=INFO

if [ -n "$WANDB_KEY" ]; then
  export WANDB_API_KEY=$WANDB_KEY
elif [ -f "$HOME/.wandb_apikey" ]; then
  export WANDB_API_KEY=$(cat $HOME/.wandb_apikey)
fi
export WANDB_MODE=${WANDB_API_KEY:+online}
export WANDB_MODE=${WANDB_MODE:-offline}

source /home/bourgois/miniconda3/etc/profile.d/conda.sh
conda activate /home/bourgois/miniconda3/envs/bevdiffuser

cd /home/bourgois/Project/BEVFormer
export PYTHONPATH=$PWD:$PWD/tools:$PYTHONPATH

CONFIG=projects/configs/bevformer/bevformer_adapter_jepa_instance_tracking.py
WORKDIR=/transfer/NaTaMaPa/bev_instance_tracking

mkdir -p /home/bourgois/Project/BEVFormer/slurm_logs
mkdir -p $WORKDIR


srun bash -c "
  TORCHRUN_ARGS=\"--node_rank=\${SLURM_PROCID} \
     --master_addr=\${MASTER_ADDR} \
     --master_port=\${MASTER_PORT} \
     --nnodes=\${SLURM_NNODES} \
     --nproc_per_node=2\"

  torchrun \${TORCHRUN_ARGS} tools/train.py \
    $CONFIG \
    --launcher pytorch \
    --work-dir $WORKDIR

" 2>&1 | tee $WORKDIR/train_${SLURM_JOB_ID}.log