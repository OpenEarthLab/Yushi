#!/bin/bash

source /mnt/shared-storage-user/zhuangpeiqin/miniconda3/etc/profile.d/conda.sh
conda activate yushi

export CUDA_HOME=/usr/local/cuda-12.1
export LD_LIBRARY_PATH=/usr/local/cuda-12.1/lib64:$LD_LIBRARY_PATH
export PATH=/usr/local/cuda-12.1/bin:$PATH


gpus=1

if [ "$gpus" -ge 1 ]; then
    nt_per_node=$gpus
else
    nt_per_node=1
fi
echo $nt_per_node
node_num=1
single_gpus=`expr $gpus / $node_num`

cpus=20



while true
do 
  PORT=$((((RANDOM<<15)|RANDOM)%49152 + 10000))
  break
done
echo $PORT



# export TORCH_DISTRIBUTED_DEBUG=DETAIL

CFG_PATH=./configs/Yushi3D.yaml

export OMP_NUM_THREADS=1


torchrun \
--standalone \
--nnodes=1 \
--nproc_per_node=1 \
--master_port=${PORT} train.py \
--init_method 'tcp://127.0.0.1:'$PORT \
-c  $CFG_PATH \
--world_size 1 \
--per_cpus 10 \
--tensor_model_parallel_size 1 \
--outdir 'experiments' \
--resume \
--resume_cfg_file $CFG_PATH \
--desc  'bs10'


#
sleep 2
rm -f batchscript-*
