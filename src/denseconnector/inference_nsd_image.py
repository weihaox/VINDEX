#!/usr/bin/env python
# -*- coding: utf-8 -*-
'''
@File    :   inference_nsd_image.py
@Time    :   2024/02/20 19:40:45
@Author  :   Weihao Xia 
@Version :   1.0
@Desc    :   
@Usage   :   img_size=384 mllm_name='dc-llava-v1.5-7b' mm_hidden_size=3456 hidden_size=4096  feat_dim=1152
             img_size=384 mllm_name='dc-llava-v1.5-13b' mm_hidden_size=3456 hidden_size=5120  feat_dim=1152
             python src/denseconnector/inference_nsd_image.py  --subj 1 --img_size $img_size --feat_dim $feat_dim  \
                --data_path '/home/wx258/project/nsd_data' --hidden_size $hidden_size \
                --prompt 'Describe this image as simply as possible.' --mm_hidden_size=$mm_hidden_size \
                --mllm_path "/home/wx258/project/umbrae2/src/denseconnector/model_weights/${mllm_name}" \
                --save_path "train_logs/evaluation/images/${mllm_name}_pix${img_size}"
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
from model.model import VisionEncoderDC
from model.utils import seed_everything, extract_id_bbox_caption
from model.mm_utils import dense_connector, tokenizer_image_token, IMAGE_TOKEN_INDEX
from model.multimodal_projector.builder import build_vision_projector

parser = argparse.ArgumentParser()
parser.add_argument('--mllm_path', default='/home/wx258/project/umbrae2/src/llava/llava/model_weights/llava-v1.5-7b')
parser.add_argument('--mm_projector_type', type=str, default='mlp2x_gelu', help='type of mm_projector')
parser.add_argument('--use_densefeats', action='store_true', help='output directly dense features in image encoder')
parser.add_argument('--dc_type', type=str, default='dci', help='type of dense connector')
parser.add_argument('--mm_hidden_size', type=int, default=4096, help='hidden size before mm_projector')
parser.add_argument('--hidden_size', type=int, default=3456, help='hidden size after mm_projector')
parser.add_argument('--img_size', type=int, help='input image size', default=336)
parser.add_argument('--feat_dim', type=int, help='feature: 1024 (CLIP) / 1152 (SigLIP) (ViT) or 4096/5120 (LLM)', default=1152)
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

image2emb = VisionEncoderDC(vision_tower='siglip', img_size=img_size)

image2emb.to(device)

print('inference: predict image features from image...')
image_feats_list = []
for val_i, (voxel, image) in enumerate(val_dl): 
    with torch.no_grad():
        with torch.amp.autocast(dtype=torch.float16, device_type='cuda'):
            image_features, image_forward_outs = image2emb.encode_image(image.to(device))
            # dense connector
            image_feats = dense_connector(image_features, image_forward_outs, is_siglip=True, dc_type=dc_type)
            image_feats_list.append(image_feats)

# assign image features to the predicted features from fmri
image_features_all = torch.cat(image_feats_list, dim=0)
print(f"image_features.shape: {image_features_all.shape}") # torch.Size([982, 729, 3456])

if feat_dim == 1152:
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
    print(f"image_features.shape after mm_projector: {image_mm_features.shape}")

del image_feats_list, image_features, image2emb, mm_projector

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
            output_ids = model.generate(input_ids=input_ids, inputs_embeds=new_input_embeds, max_new_tokens=1000)
    print(f"done generated in {time.time() - st_time} seconds")

    input_token_len = input_ids.shape[1]
    response = tokenizer.batch_decode(output_ids[:, input_token_len:], skip_special_tokens=True)[0]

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