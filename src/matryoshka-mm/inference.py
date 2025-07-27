#!/usr/bin/env python
# -*- coding: utf-8 -*-
'''
@File    :   inference.py
@Time    :   2024/02/20 16:54:30
@Author  :   Weihao Xia 
@Version :   1.0
@Desc    :   
@Usage   :   # mllm_name: [m3-llava-v1.5-7b, m3-llava-next-7b, llava-next-vicuna-7b-m3, llava-v1.5-vicuna-7b-m3]
             # matryoshka_vis_token_scale: [1, 9, 36, 144, 576]
             img_size=224 feat_dim=1024 hidden_size=4096 matryoshka_vis_token_scale=1
             ckpt_name='clip_224' model_name='m3-llava-next-7b'
             python src/matryoshka-mm/inference.py  --subj 1 --img_size $img_size --feat_dim $feat_dim \
                --data_path 'nsd_data' --hidden_size $hidden_size --fmri_encoder 'brainxs' \
                --prompt 'Describe this image in detail.' \
                --brainx_path "train_logs/specific_sub/sub01_dim1024/${ckpt_name}/last.pth" \
                --mllm_path "src/matryoshka-mm/model_weights/${model_name}" --matryoshka_vis_token_scale=$matryoshka_vis_token_scale \
                --save_path "train_logs/evaluation/specific_sub/sub01_${ckpt_name}_dim${feat_dim}_${model_name}_ts${matryoshka_vis_token_scale}"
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
from model.mm_utils import matryoshka_vis_token_process, tokenizer_image_token, IMAGE_TOKEN_INDEX
from model.multimodal_projector.builder import build_vision_projector

parser = argparse.ArgumentParser()
parser.add_argument('--brainx_path', default='train_logs/training_demo/best.pth')
parser.add_argument('--mllm_path', default='/home/wx258/project/umbrae2/src/llava/llava/model_weights/llava-v1.5-7b')
parser.add_argument('--matryoshka_vis_token_scale', type=int, default=None, help='scale for matryoshka_vis_token_process')
parser.add_argument('--mm_projector_type', type=str, default='mlp2x_gelu', help='type of mm_projector')
parser.add_argument('--mm_hidden_size', type=int, default=1024, help='hidden size before mm_projector')
parser.add_argument('--hidden_size', type=int, default=5120, help='hidden size after mm_projector')
parser.add_argument('--img_size', type=int, help='input image size; 336pix as default for llava-v1.5/next', default=336)
parser.add_argument('--feat_dim', type=int, help='output dimension of the fmri encoder', default=1024)
parser.add_argument('--fmri_encoder', type=str, default='brainx', help='type of brainnet', choices=['brainx', 'brainxs', 'brainx2'])
parser.add_argument('--data_path', type=str, default="nsd_data", help='path to nsd data')
parser.add_argument('--save_path', type=str, default='results', help='path to save results')
parser.add_argument('--prompt', required=True, help='prompt for the model')
parser.add_argument('--subj', type=int, default=1, choices=[1, 2, 5, 7])
parser.add_argument('--seed', type=int, default=42)
args = parser.parse_args()

# determine hidden_size based on mllm size
if '7b' in args.mllm_path:
    expected_hidden_size = 4096
elif '13b' in args.mllm_path:
    expected_hidden_size = 5120
else:
    raise ValueError("Invalid mllm_path: must contain '7b' or '13b'.")
assert args.hidden_size == expected_hidden_size, f"hidden_size must be {expected_hidden_size} for {args.mllm_path}"
print(f"Using {args.mllm_path} with hidden_size={args.hidden_size}")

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

num_feats = 256 if img_size == 224 else 576
kwargs = {'hidden_dim': 1024, 'out_dim': feat_dim, 'num_latents': num_feats}

if fmri_encoder == 'brainx':
    voxel2emb_clip = BrainX(**kwargs)
elif fmri_encoder == 'brainxs':
    # voxel2emb = BrainXS(in_dim=num_voxels, **kwargs)
    voxel2emb_clip = BrainXS(in_dim=num_voxels, hidden_dim=1024, out_dim=feat_dim, num_latents=num_feats)
elif fmri_encoder == 'brainx2':
    voxel2emb_clip = BrainX2(**kwargs)
else:
    raise ValueError("The fmri encoder is not implemented.")
voxel2emb_clip.to(device)

checkpoint = torch.load(brainx_path, map_location='cpu')
voxel2emb_clip.load_state_dict(checkpoint['model_state_dict'], strict=False)
voxel2emb_clip.eval()

# inference: predict image features from fmri
print('inference: predict image features from fmri...')
emb_voxel_clip_list = []
for val_i, (voxel, image) in enumerate(val_dl): 
    with torch.no_grad():
        with torch.autocast(dtype=torch.float16, device_type='cuda'):
        # with torch.cuda.amp.autocast():
           # repeat_index = val_i % 3
            # voxel = voxel[:,repeat_index].float()
            voxel = torch.mean(voxel, axis=1).float()
            if fmri_encoder == 'brainx':
                emb_voxel_clip = voxel2emb_clip(voxel.to(device), modal=f'fmri{subj}')
            elif fmri_encoder == 'brainxs':
                emb_voxel_clip = voxel2emb_clip(voxel.to(device))
            elif fmri_encoder == 'brainx2':
                voxel = voxel.unsqueeze(1) if voxel.dim() == 2 else voxel
                emb_voxel_clip = voxel2emb_clip(voxel.to(device), modal=f'fmri{subj}')
                
            emb_voxel_clip_list.append(emb_voxel_clip)

# assign image features to the predicted features from fmri
clip_image_features = torch.cat(emb_voxel_clip_list, dim=0)
print(f"image_features.shape: {clip_image_features.shape}")

if feat_dim == 1024:
    # load mm_projector 
    print("build mm_projector model and Load the saved mm_projector.bin")
    clip_mm_projector = build_vision_projector(args)

    pretrain_mm_mlp_adapter = mm_projector_path
    if pretrain_mm_mlp_adapter is not None:
        mm_projector_weights = torch.load(pretrain_mm_mlp_adapter, map_location='cpu')
        def get_w(weights, keyword):
            return {k.split(keyword + '.')[1]: v for k, v in weights.items() if keyword in k}
        clip_mm_projector.load_state_dict(get_w(mm_projector_weights, 'mm_projector'))
        clip_mm_projector.to(device)#("cuda:0")

    # obtain mm_projector features
    image_features = clip_mm_projector(clip_image_features.float())
    print(f"image_features.shape: {image_features.shape}")

if matryoshka_vis_token_scale != None:
    image_features = matryoshka_vis_token_process(image_features, matryoshka_vis_token_scale)
    print(f"Processing image_features with matryoshka_vis_token_process (scale: {matryoshka_vis_token_scale})")
    print(f"image_features.shape: {image_features.shape}")

# remove unnecessary variables and weights
del clip_mm_projector, voxel2emb_clip, clip_image_features, emb_voxel_clip_list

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
run_time =  []

for cur_image_idx in range(image_features.shape[0]):

    new_input_embeds = []

    for batch_idx, cur_input_ids in enumerate(input_ids):

        image_token_indices = torch.where(cur_input_ids == IMAGE_TOKEN_INDEX)[0] # tensor([35], device='cuda:0')
        
        cur_new_input_embeds = []

        while image_token_indices.numel() > 0: # torch.numel: returns the total number of elements in the input tensor.

            image_token_start = image_token_indices[0]
            cur_new_input_embeds.append(model.model.embed_tokens(cur_input_ids[:image_token_start]))

            cur_image_features = image_features[cur_image_idx]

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