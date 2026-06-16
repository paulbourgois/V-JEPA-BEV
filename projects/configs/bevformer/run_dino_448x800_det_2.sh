#!/bin/bash
#SBATCH --job-name=bev_dino_det_2
#SBATCH --account=cs-503
#SBATCH --qos=cs-503
#SBATCH --gres=gpu:4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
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

CONFIG=projects/configs/bevformer/bevformer_adapter_dino_448x800_det_2.py
WORKDIR=/transfer/NaTaMaPa/bev_dino_448x800_det_2
export NUSCENES_DATA_ROOT=${NUSCENES_DATA_ROOT:-/scratch/izar/mduric/nuscenes_trainval/}
export NUSCENES_EVAL_DATA_ROOT=${NUSCENES_EVAL_DATA_ROOT:-/transfer/NaTaMaPa/nuscenes_trainval/}

mkdir -p /home/bourgois/Project/BEVFormer/slurm_logs
mkdir -p $WORKDIR

srun bash -c "
  for required_file in \
    \"\${NUSCENES_DATA_ROOT%/}/nuscenes_infos_temporal_train.pkl\" \
    \"\${NUSCENES_DATA_ROOT%/}/nuscenes_infos_temporal_val.pkl\" \
    \"\${NUSCENES_EVAL_DATA_ROOT%/}/v1.0-trainval/category.json\"; do
    if [ ! -f \"\$required_file\" ]; then
      echo \"Missing NuScenes file on \$(hostname): \$required_file\" >&2
      exit 2
    fi
  done

  TORCHRUN_ARGS=\"--node_rank=\${SLURM_PROCID} \
     --master_addr=\${MASTER_ADDR} \
     --master_port=\${MASTER_PORT} \
     --nnodes=\${SLURM_NNODES} \
     --nproc_per_node=\${SLURM_GPUS_ON_NODE:-4}\"

  torchrun \${TORCHRUN_ARGS} tools/train.py \
    $CONFIG \
    --launcher pytorch \
    --work-dir $WORKDIR

" 2>&1 | tee $WORKDIR/train_${SLURM_JOB_ID}.log
