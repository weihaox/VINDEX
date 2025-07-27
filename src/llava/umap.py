#!/usr/bin/env python
# -*- coding: utf-8 -*-
'''
@File    :   umap.py
@Time    :   2025/03/06 01:47:30
@Author  :   Weihao Xia 
@Version :   1.0
@Desc    :   
@Usage   :   img_size=224 vision_tower='clip'
             img_size=336 vision_tower='clip'
             img_size=224 vision_tower='dino'
             python src/llava/umap.py --fmri_encoder 'brainxs' --subj 1 --img_size ${img_size}  --feat_dim 1024 \
                --data_path '/home/wx258/project/nsd_data' --vision_tower ${vision_tower} \
                --brainx_path "train_logs/specific_sub/sub01_dim1024/${vision_tower}_${img_size}/last.pth" \
                --save_path "train_logs/umap/specific_sub/sub01_${vision_tower}_${img_size}"
'''

import os
import sys
from pathlib import Path
import json
import time
import argparse
import braceexpand
import numpy as np
import webdataset as wds
import matplotlib.pyplot as plt

import torch

sys.path.append(str(Path(__file__).parent.parent)) # src as root
from model.model import VisionEncoder, BrainX, BrainXS, BrainX2

parser = argparse.ArgumentParser()
parser.add_argument('--vision_tower', type=str, default='clip', help='type of vision tower', choices=['clip', 'dino'])
parser.add_argument('--img_size', type=int, help='input image size', default=224)
parser.add_argument('--feat_dim', type=int, help='output dim for fmri_encoder', default=1024)
parser.add_argument('--fmri_encoder', type=str, default='brainx', help='type of brainnet', choices=['brainx', 'brainxs', 'brainx2'])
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

print(f'\ncreating brainencoder: {fmri_encoder}')
voxels_per_subj = {1: 15724, 2: 14278, 3: 15226, 4: 13153, 5: 13039, 6: 17907, 7: 12682, 8: 14386}
num_voxels = voxels_per_subj.get(subj)

num_feats = 256 if img_size == 224 else 576
kwargs = {'hidden_dim': 1024, 'out_dim': feat_dim, 'num_latents': num_feats}

if fmri_encoder == 'brainxs':
    voxel2emb = BrainXS(in_dim=num_voxels, hidden_dim=1024, out_dim=feat_dim, num_latents=num_feats)
elif fmri_encoder == 'brainx':
    voxel2emb = BrainX(**kwargs)
elif fmri_encoder == 'brainx2':
    voxel2emb = BrainX2(**kwargs)
else:
    raise ValueError("The fmri encoder is not implemented.")
voxel2emb.to(device)

print(f'\ncreating vsion encoder: {vision_tower}_{img_size}')
image2emb = VisionEncoder(vision_tower=vision_tower, img_size=img_size)
image2emb.to(device)

checkpoint = torch.load(brainx_path, map_location='cpu')
voxel2emb.load_state_dict(checkpoint['model_state_dict'], strict=False)
voxel2emb.eval()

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
            
            # emb_image = image2emb.encode_image(image.to(float).to(device)) # clip
            emb_image = image2emb.encode_image(image.half().to(device)) # dino

            emb_voxel_list.append(emb_voxel)
            emb_image_list.append(emb_image)

emb_voxels = torch.cat(emb_voxel_list, dim=0)
emb_images = torch.cat(emb_image_list, dim=0)

# save embeddings
torch.save(emb_voxels, os.path.join(save_path, f'emb_voxels-{vision_tower}-{img_size}.pt'))
torch.save(emb_images, os.path.join(save_path, f'emb_images-{vision_tower}-{img_size}.pt'))

# from umap.umap_ import UMAP
# print('umap plotting...')
# combined = np.concatenate((emb_images.flatten(1).detach().cpu().numpy(),
#                             emb_voxels.flatten(1).detach().cpu().numpy()), axis=0)

# reducer = UMAP(random_state=42)
# embedding = reducer.fit_transform(combined)

# colors = np.array([[0, 0, 1, .5] for i in range(len(emb_images))])
# colors = np.concatenate((colors, np.array([[0, 1, 0, .5] for i in range(len(emb_voxels))])))

# fig = plt.figure(figsize=(5, 5))
# plt.scatter(
#     embedding[:, 0],
#     embedding[:, 1],
#     c=colors)
# plt.savefig(os.path.join(outdir, f'umap-val-{vision_tower}-{img_size}.png'))