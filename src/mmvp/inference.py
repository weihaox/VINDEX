#!/usr/bin/env python
# -*- coding: utf-8 -*-
'''
@File    :   inference.py
@Time    :   2024/02/15 16:54:30
@Author  :   Weihao Xia 
@Version :   1.0
@Desc    :   
@Usage   :   python src/llava/mmvp/inference.py --fmri_encoder 'brainxs' --subj 1 \
                --data_path 'nsd_data' --prompt 'Describe this image in detail.' \
                --brainx_path 'train_logs/specific_sub/sub01_dim1024' \
                --img_size 224 --feat_dim 1024 \
                --save_path 'train_logs/evaluation/specific_sub/sub01_dim1024/sub01_clip_dino224_dim1024_mmvp'

'''

import os
import sys
from pathlib import Path
import json
import time
import argparse
import braceexpand
import webdataset as wds

import torch
from transformers import LlamaTokenizer, LlamaForCausalLM
from torchvision.transforms import ToPILImage

sys.path.append(str(Path(__file__).parent.parent)) # src as root
from model.model import BrainX, BrainXS, BrainX2
from model.utils import extract_id_bbox_caption, seed_everything
from model.mm_utils import tokenizer_image_token, IMAGE_TOKEN_INDEX
from model.multimodal_projector.builder import build_vision_projector

parser = argparse.ArgumentParser()
parser.add_argument('--brainx_path', default='train_logs/training_demo/best.pth')
parser.add_argument('--mllm_path', default='/home/wx258/project/mmvp/LLaVA/model_weights/mof_llava_models')
parser.add_argument('--mm_projector_type', type=str, default='mlp2x_gelu', help='type of mm_projector')
parser.add_argument('--mm_hidden_size', type=int, default=1024, help='hidden size before mm_projector')
parser.add_argument('--hidden_size', type=int, default=5120, help='hidden size after mm_projector')
parser.add_argument('--img_size', type=int, help='input image size', default=224)
parser.add_argument('--feat_dim', type=int, help='output dimension of the fmri encoder', default=1024)
parser.add_argument('--fmri_encoder', type=str, default='brainx', help='type of brainnet', choices=['brainx', 'brainxs', 'brainx2'])
parser.add_argument('--data_path', type=str, default="nsd_data", help='path to nsd data')
parser.add_argument('--save_path', type=str, default='results', help='path to save results')
parser.add_argument('--prompt', required=True, help='prompt for the model')
parser.add_argument('--subj', type=int, default=1, choices=[1, 2, 5, 7])
parser.add_argument('--seed', type=int, default=42)
args = parser.parse_args()

mm_projector_path = os.path.join(args.mllm_path, 'mm_projector.bin')
assert args.hidden_size == 5120, f"hidden_size must be 5120 for {args.mllm_path}" # only mmvp 13b model is supported
print(f"Using {args.mllm_path} with hidden_size={args.hidden_size}")

# create global variables without the args prefix
for attribute_name in vars(args).keys():
    globals()[attribute_name] = getattr(args, attribute_name)
    
# need non-deterministic CuDNN for conv3D to work
seed_everything(seed, cudnn_deterministic=False)

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

# prepare models and data loaders
print('prepare NSD webdataset data...')
val_url = f"{data_path}/webdataset_avg_split/test/test_subj0{subj}_" + "{0..1}.tar"
meta_url = f"{data_path}/webdataset_avg_split/metadata_subj0{subj}.json"
num_val = 982

# result_dir = os.path.join(os.path.dirname(__file__), 'results/sub{:02d}_dim{}'.format(subj, feat_dim)) 
result_dir = os.path.join(save_path, 'sub{:02d}_dim{}'.format(subj, feat_dim)) 
os.makedirs(result_dir, exist_ok=True)

# save config in a json file
args_dict = vars(args)
with open(os.path.join(result_dir, 'config.json'), 'w') as file:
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

num_feats = 256 if img_size == 224 else 576
kwargs = {'hidden_dim': 1024, 'out_dim': feat_dim, 'num_latents': num_feats}

if fmri_encoder == 'brainx':
    voxel2emb_clip = BrainX(**kwargs)
    voxel2emb_dino = BrainX(**kwargs)
elif fmri_encoder == 'brainxs':
    # voxel2emb = BrainXS(in_dim=num_voxels, **kwargs)
    voxel2emb_clip = BrainXS(in_dim=num_voxels, hidden_dim=1024, out_dim=feat_dim, num_latents=256)
    voxel2emb_dino = BrainXS(in_dim=num_voxels, hidden_dim=1024, out_dim=feat_dim, num_latents=256)
elif fmri_encoder == 'brainx2':
    voxel2emb_clip = BrainX2(**kwargs)
    voxel2emb_dino = BrainX2(**kwargs)
else:
    raise ValueError("The fmri encoder is not implemented.")
voxel2emb_clip.to(device)
voxel2emb_dino.to(device)

clip_path = f"{brainx_path}/clip_{img_size}/last.pth"
dino_path = f"{brainx_path}/dino_{img_size}/last.pth"

checkpoint = torch.load(clip_path, map_location='cpu')
voxel2emb_clip.load_state_dict(checkpoint['model_state_dict'], strict=False)
voxel2emb_clip.eval()

checkpoint = torch.load(dino_path, map_location='cpu')
voxel2emb_dino.load_state_dict(checkpoint['model_state_dict'], strict=False)
voxel2emb_dino.eval()

# inference: predict image features from fmri
print('inference: predict image features from fmri...')
emb_voxel_clip_list, emb_voxel_dino_list = [], []
for val_i, (voxel, image) in enumerate(val_dl): 
    with torch.no_grad():
        with torch.autocast(dtype=torch.float16, device_type='cuda'):
        # with torch.cuda.amp.autocast():
           # repeat_index = val_i % 3
            # voxel = voxel[:,repeat_index].float()
            voxel = torch.mean(voxel, axis=1).float()
            if fmri_encoder == 'brainx':
                emb_voxel_clip = voxel2emb_clip(voxel.to(device), modal=f'fmri{subj}')
                emb_voxel_dino = voxel2emb_dino(voxel.to(device), modal=f'fmri{subj}')
            elif fmri_encoder == 'brainxs':
                emb_voxel_clip = voxel2emb_clip(voxel.to(device))
                emb_voxel_dino = voxel2emb_dino(voxel.to(device))
            elif fmri_encoder == 'brainx2':
                voxel = voxel.unsqueeze(1) if voxel.dim() == 2 else voxel
                emb_voxel_clip = voxel2emb_clip(voxel.to(device), modal=f'fmri{subj}')
                emb_voxel_dino = voxel2emb_dino(voxel.to(device), modal=f'fmri{subj}')
                
            emb_voxel_clip_list.append(emb_voxel_clip)
            emb_voxel_dino_list.append(emb_voxel_dino)

# assign image features to the predicted features from fmri
clip_image_features = torch.cat(emb_voxel_clip_list, dim=0)
dino_image_features = torch.cat(emb_voxel_dino_list, dim=0)
print(f"image_features.shape: {clip_image_features.shape}")

if feat_dim == 1024:
    # load mm_projector 
    print("build mm_projector model and Load the saved mm_projector.bin")
    clip_mm_projector = build_vision_projector(args)
    dino_mm_projector = build_vision_projector(args)

    pretrain_mm_mlp_adapter = mm_projector_path
    if pretrain_mm_mlp_adapter is not None:
        mm_projector_weights = torch.load(pretrain_mm_mlp_adapter, map_location='cpu')
        def get_w(weights, keyword):
            return {k.split(keyword + '.')[1]: v for k, v in weights.items() if keyword in k}
        clip_mm_projector.load_state_dict(get_w(mm_projector_weights, 'mm_projector'))
        clip_mm_projector.to(device)#("cuda:0")

    pretrain_dino_mm_mlp_adapter = mm_projector_path
    if pretrain_dino_mm_mlp_adapter is not None:
        dino_mm_projector_weights = torch.load(pretrain_dino_mm_mlp_adapter, map_location='cpu')
        def get_w(weights, keyword):
            return {k.split(keyword + '.')[1]: v for k, v in weights.items() if keyword in k}
        dino_mm_projector.load_state_dict(get_w(dino_mm_projector_weights, 'dino_mm_projector'))
        dino_mm_projector.to(device)#("cuda:0")

    # obtain mm_projector features
    image_features_clip = clip_mm_projector(clip_image_features.float())
    image_features_dino = dino_mm_projector(dino_image_features.float())
    print(f"image_features.shape: {image_features_clip.shape}")

# remove unnecessary variables and weights
del clip_mm_projector, dino_mm_projector, voxel2emb_clip, voxel2emb_dino
del clip_image_features, dino_image_features, emb_voxel_clip_list, emb_voxel_dino_list

# process prompt
system = "A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions. USER: "
prompt = system + '<image>\n' + prompt + " ASSISTANT:"
print(f"prompt: {prompt}")

# load mllm
tokenizer = LlamaTokenizer.from_pretrained(mllm_path) # , padding_side='left')
model = LlamaForCausalLM.from_pretrained(mllm_path, torch_dtype=torch.bfloat16) #,low_cpu_mem_usage=True)
model.to(device)

# input_ids = tokenizer(input_text, return_tensors="pt").input_ids.to(device)
input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).to(device)

cap_result = {}
run_time = []
for cur_image_idx in range(image_features_clip.shape[0]):

    new_input_embeds = []

    for batch_idx, cur_input_ids in enumerate(input_ids):

        image_token_indices = torch.where(cur_input_ids == IMAGE_TOKEN_INDEX)[0] # tensor([35], device='cuda:0')
        
        cur_new_input_embeds = []

        while image_token_indices.numel() > 0: # torch.numel: returns the total number of elements in the input tensor.

            cur_image_features_clip = image_features_clip[cur_image_idx]
            cur_image_features_dino = image_features_dino[cur_image_idx]

            image_token_start = image_token_indices[0]
            cur_new_input_embeds.append(model.model.embed_tokens(cur_input_ids[:image_token_start]))

            num_patches, clip_dim = cur_image_features_clip.shape

            clip_dtype = cur_image_features_clip.dtype

            # Interleave features
            merged_features = torch.empty(2*num_patches, clip_dim, dtype = clip_dtype)
            merged_features[0::2] = cur_image_features_clip
            merged_features[1::2] = cur_image_features_dino

            cur_new_input_embeds.append(merged_features)

            cur_input_ids = cur_input_ids[image_token_start+1:]
            image_token_indices = torch.where(cur_input_ids == IMAGE_TOKEN_INDEX)[0]
        
        if cur_input_ids.numel() > 0:
            cur_new_input_embeds.append(model.model.embed_tokens(cur_input_ids))

        cur_new_input_embeds = [x.to(device) for x in cur_new_input_embeds]
        cur_new_input_embeds = torch.cat(cur_new_input_embeds, dim=0)
        new_input_embeds.append(cur_new_input_embeds)
    
    new_input_embeds = torch.stack(new_input_embeds, dim=0)

    st_time = time.time()
    with torch.inference_mode():
        with torch.autocast(dtype=torch.float16, device_type='cuda'):
            # output_ids = model.generate(input_ids=input_ids, inputs_embeds=new_input_embeds)
            output_ids = model.generate(
                input_ids=input_ids,
                inputs_embeds=new_input_embeds,
                max_new_tokens=192)
    runtime = time.time() - st_time
    print(f"done generated in {runtime} seconds")
    run_time.append(runtime)

    input_token_len = input_ids.shape[1]
    response = tokenizer.batch_decode(output_ids[:, input_token_len:], skip_special_tokens=True)[0]

    # print(f"input: {input_text}")
    print(f"response: {response.strip(' <s></s>')}")

    # save response in a txt file
    with open(os.path.join(result_dir, 'response.txt'), 'a') as f:
        f.write(f'response_{cur_image_idx}: \n')
        f.write(response + '\n')

    # save response in a json file
    bbox, caption = extract_id_bbox_caption(response)
    cap_result[str(cur_image_idx)] = caption # {image_name: caption; ...}

with open(os.path.join(result_dir, 'fmricap.json'), 'w') as f:
    json.dump(cap_result, f)

print(f"average runtime: {sum(run_time) / len(run_time)} seconds")
print('done!')