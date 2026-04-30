#!/bin/bash

export CUDA_VISIBLE_DEVICES="0"

python Test_PTModels.py \
--model_name ACL_ViT16 \
--exp_name 3x_g2s0 \
--save_path {Put your save path here} \
