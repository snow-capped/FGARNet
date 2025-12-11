# Infrared Small Target Detection with Scale and Location Sensitivity

## Overview
![](assert/overview.png)

## Introduction
This repository is the official implementation of our paper: Infrared Small Target Detection with Scale and Location Sensitivity.

We propose FGARNet based on our analysis of the frequency characteristics of infrared small targets and the study of aliasing issues in IRSTD.

1. We propose FGARNet based on our analysis of the frequency characteristics of infrared small targets and the study of aliasing issues in IRSTD.
   
2. We propose the Bidirectional Frequency Filter (BFF) module based on the frequency characteristic of infrared small targets.
   
3. We propose the Wavelet Rectifying Downsampling (WRD) module to mitigate aliasing in IRSTD.

4. Proposed FGARNet outperforms state-of-the-art approaches on the IRSTD-1k, NUDT-SIRST, and NUAA-SIRST datasets.

## Usage


#### Training
```
python train.py --dataset 'IRSTD-1k' --train_batch_size 4 --gpus 0
```
#### Testing
```
python test.py --dataset 'IRSTD-1k' --model_dir 'weights/IRSTD_1k_best.tar' --test_batch_size 8 --gpus 0
```

## Visual Results
<img src="assert/visual_result.png" style="width:800px">

## Referrences

Boyang Li, Chao Xiao, Longguang Wang, et al. Dense Nested Attention Network for Infrared Small Target Detection. IEEE Trans. Image Process. 32: 1745-1758 (2023) [[code]](https://github.com/YeRen123455/Infrared-Small-Target-Detection)
