#!/bin/bash

export CUDA_VISIBLE_DEVICES="0,1"
export OMP_NUM_THREADS="4"

torchrun --nproc_per_node=2 --master_port=29511 \
Train_ACL.py \
--model_name ACL \
--train_config Exp_ACL_v1 \
--exp_name 3x_g2s0 \
--save_path {Put your save path here} \