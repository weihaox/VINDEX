#!/usr/bin/env python
# -*- coding: utf-8 -*-
'''
@File    :   umap.py
@Time    :   2025/03/06 02:44:18
@Author  :   Weihao Xia 
@Version :   1.0
@Desc    :   
@Usage   :   vision_tower='siglip' img_size=384
             python src/denseconnector/umap.py  --subj 1 --fmri_encoder 'brainxs' --img_size $img_size  \
                --data_path '/home/wx258/project/nsd_data'  \
                --brainx_path "train_logs/specific_sub/sub01_dim3456/siglip_384/last.pth" \
                --save_path "train_logs/umap/specific_sub/sub01_${vision_tower}_${img_size}"
'''

import os
import sys
from pathlib import Path
import json
import time
import argparse
import braceexpand
import webdataset as wds
import matplotlib.pyplot as plt

import torch

sys.path.append(str(Path(__file__).parent.parent)) # src as root
from model.model import VisionEncoderDC, BrainX, BrainXS, BrainX2
from model.mm_utils import dense_connector

parser = argparse.ArgumentParser()
parser.add_argument('--vision_tower', type=str, default='siglip', help='type of vision tower', choices=['clip', 'siglip'])
parser.add_argument('--img_size', type=int, help='input image size', default=384)
parser.add_argument('--feat_dim', type=int, help='output dimension of the fmri encoder: 1024 (CLIP), 1152 (SigLIP), 3456 (DC)', default=3456)
parser.add_argument('--fmri_encoder', type=str, default='brainx', help='type of brainnet', choices=['brainx', 'brainxs', 'brainx2'])
parser.add_argument('--dc_type', type=str, default='dci', help='type of dense connector')
parser.add_argument('--subj', type=int, default=1, choices=[1, 2, 5, 7])
parser.add_argument('--brainx_path', default='train_logs/training_demo/best.pth')
parser.add_argument('--data_path', type=str, default="nsd_data", help='path to nsd data')
parser.add_argument('--save_path', type=str, default='results', help='path to save results')
args = parser.parse_args()


# create global variables without the args prefix
for attribute_name in vars(args).keys():
    globals()[attribute_name] = getattr(args, attribute_name)
    
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

# prepare models and data loaders
print('prepare NSD webdataset data...')
val_url = f"{data_path}/webdataset_avg_split/test/test_subj0{subj}_" + "{0..1}.tar"
meta_url = f"{data_path}/webdataset_avg_split/metadata_subj0{subj}.json"
num_val = 982

os.makedirs(save_path, exist_ok=True)

# save config in a json file
args_dict = vars(args)
with open(os.path.join(save_path, 'config.json'), 'w') as file:
    json.dump(args_dict, file, indent=4)

print('prepare train and validation dataloaders...')
to_tuple = ["voxels", "images"]
val_batch_size = 1
split_by_node = lambda urls: urls
val_url = list(braceexpand.braceexpand(val_url))
val_data = wds.WebDataset(val_url, resampled=False, cache_dir=data_path, nodesplitter=split_by_node) \
    .decode("torch")\
    .rename(images="jpg;png", voxels='nsdgeneral.npy', trial="trial.npy", coco="coco73k.npy", reps="num_uniques.npy") \
    .to_tuple(*to_tuple) \
    .batched(val_batch_size, partial=False)

val_dl = torch.utils.data.DataLoader(val_data, batch_size=None, num_workers=1, shuffle=False)

voxels_per_subj = {1: 15724, 2: 14278, 3: 15226, 4: 13153, 5: 13039, 6: 17907, 7: 12682, 8: 14386}
num_voxels = voxels_per_subj.get(subj)

num_feats = 256 if img_size == 224 else 576 if img_size == 336 else 729 # 384
kwargs = {'hidden_dim': 1024, 'out_dim': feat_dim, 'num_latents': num_feats}

if fmri_encoder == 'brainxs':
    voxel2emb = BrainXS(in_dim=num_voxels, **kwargs)
elif fmri_encoder == 'brainx':
    voxel2emb = BrainX(**kwargs)
elif fmri_encoder == 'brainx2':
    voxel2emb = BrainX2(**kwargs)
else:
    raise ValueError("The fmri encoder is not implemented.")
voxel2emb.to(device)

checkpoint = torch.load(brainx_path, map_location='cpu')
voxel2emb.load_state_dict(checkpoint['model_state_dict'], strict=False)
voxel2emb.eval()

image2emb = VisionEncoderDC(vision_tower=vision_tower, img_size=img_size)
image2emb.to(device)

print('inference: predict features from fmri and image...')
emb_voxel_list, emb_image_list = [], []
for val_i, (voxel, image) in enumerate(val_dl): 
    with torch.no_grad():
        with torch.autocast(dtype=torch.float16, device_type='cuda'):
        # with torch.cuda.amp.autocast():
           # repeat_index = val_i % 3
            # voxel = voxel[:,repeat_index].float()
            voxel = torch.mean(voxel, axis=1).float()
            if fmri_encoder == 'brainx':
                emb_voxel = voxel2emb(voxel.to(device), modal=f'fmri{subj}')
            elif fmri_encoder == 'brainxs':
                emb_voxel = voxel2emb(voxel.to(device))
            elif fmri_encoder == 'brainx2':
                voxel = voxel.unsqueeze(1) if voxel.dim() == 2 else voxel
                emb_voxel = voxel2emb(voxel.to(device), modal=f'fmri{subj}')
            
            image_features, image_forward_outs = image2emb.encode_image(image.to(device))
            emb_image = dense_connector(image_features, image_forward_outs, is_siglip=True, dc_type=dc_type)

            emb_voxel_list.append(emb_voxel)
            emb_image_list.append(emb_image)

# assign image features to the predicted features from fmri
emb_voxels = torch.cat(emb_voxel_list, dim=0)
emb_images = torch.cat(emb_image_list, dim=0)

# save embeddings
torch.save(emb_voxels, os.path.join(save_path, f'emb_voxels-{vision_tower}-{img_size}.pt'))
torch.save(emb_images, os.path.join(save_path, f'emb_images-{vision_tower}-{img_size}.pt'))