# SyntheticSSL (CVPR’26)

Official pytorch implementation of out paper:

>  **[How Far Can We Go With Synthetic Data for Audio-Visual Sound Source Localization?](https://mm.kaist.ac.kr/pubs/pdfs/senocak26a.pdf)**  
>
> [Arda Senocak*](https://ardasnck.github.io/), [Sooyoung Park*](https://sites.google.com/view/sooyoungpark), [Tae-Hyun Oh](https://ami.kaist.ac.kr/members/tae-hyun-oh) ,[Joon Son Chung](https://mmai.io/joon/) (* Equal Contribution)
>
>  CVPR 2026


## Introduction

<img src="./asset/summary_cvpr.png" alt="image" width="100%">

This repository contains the implementation of SyntheticSSL. Our code is based on the Audio-Grounded Contrastive Learning (ACL) framework, adapted for synthetic data experiments.

## Required packages

- Python = 3.12
- Pytorch = 2.5.1
- transformers = 4.46.3

### Installation

```bash
$ conda install python=3.12
$ pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
$ pip install transformers==4.46.3
$ pip install tensorboard opencv-python scikit-learn
```

## Data preparation

**Important Note:** All audio samples must be converted to 16kHz, and for detailed instructions, refer to the readme in each dataset-specific directory.

- **Dataset**
    - VGG-Sound: [[Link]](https://www.robots.ox.ac.uk/~vgg/data/vggsound/)
        - VGG-SS: [[Link]](https://www.robots.ox.ac.uk/~vgg/research/lvs/)
    - AVSBench: [[Link]](http://www.avlbench.opennlplab.cn/dataset/avsbench)
    - VPO: [[Link]](https://github.com/cyh-0/CAVP?tab=readme-ov-file)
    - IS4: [[Link]](https://github.com/kaistmm/SSLalignment)
        - Referred to as IS3 on the linked page.
    - VGGSynth1 [[Link]](https://huggingface.co/datasets/swimmiing/VGGSynth1)
      - Synthetic VGGSound Clone1
    - VGGSynth2 [[Link]](https://huggingface.co/datasets/swimmiing/VGGSynth2)
      - Synthetic VGGSound Clone2

## Model preparation

Downloading pretrained model (audio backbone) in pretrain folder
- BEATs: https://github.com/microsoft/unilm/tree/master/beats
  - BEATs_iter3_plus_AS2M_finedtuned_on_AS2M_cpt2.pt


## Training

- Ensure that you check the .sh files and set the `$ export CUDA_VISIBLE_DEVICES=”**”` according to your hardware setup.
- Make sure that `—model_name` corresponds to the configuration file located at `./config/model/{-model_name}.yaml`.
- Model files (.pth) will be saved in the directory `{—save_path}/Train_record/{-model_name}_{-exp_name}/`.
- Review the configuration settings in `./config/train/{-train_config}.yaml` to ensure they match your training requirements.
- Choose one of the following methods to initiate training:

```bash
$ sh SingleGPU_Experiment.sh. # For single GPU setup
$ sh Distributed_Experiment.sh. # For multi-GPU setup (DDP)
```

## Test

- Before testing, please review the .sh file and set the `$ export CUDA_VISIBLE_DEVICES=”**”` environment variable according to your hardware configuration.
- Ensure that the `—model_name` parameter corresponds to the configuration file located at `./config/model/{-model_name}.yaml`.
- Model files (.pth) located in the directory `{—save_path}/{-model_name}_{-exp_name}/Param_{-epochs}.pth` will be used for testing.
- The `—epochs` parameter can accept either an integer or a list of integers (e.g., 1, 2, 3).
- If `—epochs` is left unspecified (null), the default model file `{—save_path}/Train_record/{-model_name}_{-exp_name}/Param_best.pth` will be used for testing.

```bash
$ sh Test_PTModels
```

## P**retrained models**

**Important Note:** After downloading the Param_best.pth file, move it to the directory `{—save_path}/{-model_name}_{-exp_name}/` before use.

- (Syn1_Image, Syn1_Audio): [[Link]](https://drive.google.com/file/d/1mWPm_DhnnIburffNKa4_ITSaQvWIEFFt/view?usp=sharing)
    - All images and audio from Synthetic VGGSound Clone1
- (Syn1_Image, Real_Audio): [[Link]](https://drive.google.com/file/d/16OiYFXN5wkxaE2krJ8P3Te28am5i2ekW/view?usp=sharing)
    - All images from Synthetic VGGSound Clone1
- 3x scale (Table 3 (C)) [[Link]](https://drive.google.com/file/d/1FzB7xSQgmh84YFCsuBOrZmxV9mIP2f8b/view?usp=sharing)
    - (Real_Image, Real_Audio) $\cup$ (Syn1_Image, Real_Audio) $\cup$ (Syn2_Image, Real_Audio): 



## **Citation**

If you use this project, please cite this project as:

```latex
@inproceedings{senocak2026howfar,
      title={How Far Can We Go With Synthetic Data for Audio-Visual Sound Source Localization?},
      author={Senocak, Arda and Park, Sooyoung and Oh, Tae-Hyun and Chung, Joon Son}, 
      booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
      year={2026},
}
```
