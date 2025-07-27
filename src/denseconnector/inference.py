#!/usr/bin/env python
# -*- coding: utf-8 -*-
'''
@File    :   inference.py
@Time    :   2025/03/02 11:06:18
@Author  :   Weihao Xia 
@Version :   1.0
@Desc    :   
@Usage   :   vision_tower='siglip' img_size=384  feat_dim=3456 mm_hidden_size=3456 ckpt_name='siglip_384/epoch500'
             mllm_name='dc-llava-v1.5-7b' hidden_size=4096 # mllm_name='dc-llava-v1.5-13b' hidden_size=5120
             python src/denseconnector/inference.py  --subj 1 --fmri_encoder 'brainxs' --img_size $img_size  \
                --data_path 'nsd_data' --feat_dim $feat_dim --hidden_size $hidden_size \
                --prompt 'Describe this image in detail.' --mm_hidden_size=$mm_hidden_size \
                --mllm_path "/home/wx258/project/vindex/src/denseconnector/model_weights/${mllm_name}" \
                --brainx_path "train_logs/specific_sub/sub01_dim${feat_dim}/${ckpt_name}/last.pth" \
                --save_path "train_logs/evaluation/specific_sub/sub01_${vision_tower}_${img_size}_dim${feat_dim}_${mllm_name}"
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
from model.utils import seed_everything, extract_id_bbox_caption
from model.mm_utils import dense_connector, tokenizer_image_token, IMAGE_TOKEN_INDEX
from model.multimodal_projector.builder import build_vision_projector

parser = argparse.ArgumentParser()
parser.add_argument('--brainx_path', default='train_logs/training_demo/best.pth')
parser.add_argument('--mllm_path', default='/home/wx258/project/vindex/src/llava/llava/model_weights/llava-v1.5-7b')
parser.add_argument('--mm_projector_type', type=str, default='mlp2x_gelu', help='type of mm_projector')
parser.add_argument('--mm_hidden_size', type=int, default=1024, help='hidden size before mm_projector')
parser.add_argument('--hidden_size', type=int, default=5120, help='hidden size after mm_projector')
parser.add_argument('--img_size', type=int, help='input image size', default=384)
parser.add_argument('--feat_dim', type=int, help='output dimension of the fmri encoder: 1024 (CLIP), 1152 (SigLIP), 3456 (DC)', default=3456)
parser.add_argument('--fmri_encoder', type=str, default='brainx', help='type of brainnet', choices=['brainx', 'brainxs', 'brainx2'])
parser.add_argument('--data_path', type=str, default="nsd_data", help='path to nsd data')
parser.add_argument('--save_path', type=str, default='results', help='path to save results')
parser.add_argument('--prompt', required=True, help='prompt for the model')
parser.add_argument('--subj', type=int, default=1, choices=[1, 2, 5, 7])
parser.add_argument('--seed', type=int, default=42)
args = parser.parse_args()

mm_projector_path = os.path.join(args.mllm_path, 'mm_projector.bin')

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

# inference: predict image features from fmri
print('inference: predict image features from fmri...')
image_feats_list = []
for val_i, (voxel, image) in enumerate(val_dl): 
    with torch.no_grad():
        with torch.autocast(dtype=torch.float16, device_type='cuda'):
        # with torch.cuda.amp.autocast():
           # repeat_index = val_i % 3
            # voxel = voxel[:,repeat_index].float()
            voxel = torch.mean(voxel, axis=1).float()
            if fmri_encoder == 'brainx':
                image_feats = voxel2emb(voxel.to(device), modal=f'fmri{subj}')
            elif fmri_encoder == 'brainxs':
                image_feats = voxel2emb(voxel.to(device))
            elif fmri_encoder == 'brainx2':
                voxel = voxel.unsqueeze(1) if voxel.dim() == 2 else voxel
                image_feats = voxel2emb(voxel.to(device), modal=f'fmri{subj}')
                
            image_feats_list.append(image_feats)

# assign image features to the predicted features from fmri
image_features_all = torch.cat(image_feats_list, dim=0)
print(f"image_features.shape: {image_features_all.shape}") # torch.Size([982, 729, 3456])

if feat_dim == 3456: 
    # feature before connector: 1024 for CLIP, 1152 for SigLIP, 3456 for DC
    # load mm_projector 
    print("build mm_projector model and Load the saved mm_projector.bin")
    mm_projector = build_vision_projector(args)

    pretrain_mm_mlp_adapter = mm_projector_path
    if pretrain_mm_mlp_adapter is not None:
        mm_projector_weights = torch.load(pretrain_mm_mlp_adapter, map_location='cpu')
        def get_w(weights, keyword):
            return {k.split(keyword + '.')[1]: v for k, v in weights.items() if keyword in k}
        mm_projector.load_state_dict(get_w(mm_projector_weights, 'mm_projector'))
        mm_projector.to(device)#("cuda:0")

    # obtain mm_projector features
    image_mm_features = mm_projector(image_features_all.float())
    print(f"image_features.shape after mm_projector: {image_mm_features.shape}") # torch.Size([982, 729, 4096])

del image_feats_list, image_feats, voxel2emb, mm_projector, checkpoint, mm_projector_weights, val_data, val_dl

# process prompt
system = "A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions. USER: "
prompt = system + '<image>\n' + prompt + " ASSISTANT:"
print(f"prompt: {prompt}")

# load mllm
tokenizer = LlamaTokenizer.from_pretrained(mllm_path) # , padding_side='left')
# OOM if without torch_dtype=torch.bfloat16
model = LlamaForCausalLM.from_pretrained(mllm_path, torch_dtype=torch.bfloat16) # low_cpu_mem_usage=True)
model.to(device)

# input_ids = tokenizer(input_text, return_tensors="pt").input_ids.to(device)
input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).to(device)

cap_result = {}
run_time = []
# https://github.com/mu-cai/matryoshka-mm/blob/main/llava/model/llava_arch.py#L147
for cur_image_idx in range(image_mm_features.shape[0]):

    new_input_embeds = []

    for batch_idx, cur_input_ids in enumerate(input_ids):

        image_token_indices = torch.where(cur_input_ids == IMAGE_TOKEN_INDEX)[0] # tensor([35], device='cuda:0')
        
        cur_new_input_embeds = []

        while image_token_indices.numel() > 0: # torch.numel: returns the total number of elements in the input tensor.

            image_token_start = image_token_indices[0]
            cur_new_input_embeds.append(model.model.embed_tokens(cur_input_ids[:image_token_start]))

            cur_image_features = image_mm_features[cur_image_idx]
            cur_new_input_embeds.append(cur_image_features)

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
            output_ids = model.generate(input_ids=input_ids, inputs_embeds=new_input_embeds, max_new_tokens=192)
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

avg_runtime = sum(run_time) / len(run_time)
print(f"average runtime: {avg_runtime} seconds")
with open(os.path.join(result_dir, 'runtime.txt'), 'w') as f:
    f.write(f"average runtime: {avg_runtime} seconds\n")
print("done!")