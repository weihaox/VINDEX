# !/usr/bin/env python
# -*- coding: utf-8 -*-
'''
@File    :   save_mm_adapter.py
@Time    :   2025/02/17 11:34:52
@Author  :   Weihao Xia
@Version :   2.0
@Desc    :   save mm_projector.bin from dc
@Usage   :   python save_mm_adapter.py --model_path 'dc-llava-v1.5-7b' --output 'dc-llava-v1.5-7b/mm_projector.bin' --hidden_size 4096
             python save_mm_adapter.py --model_path 'dc-llava-v1.5-13b' --output 'dc-llava-v1.5-13b/mm_projector.bin' --hidden_size 5120
'''

import os
import re
import sys
from pathlib import Path
import json
import argparse
from collections import defaultdict
from safetensors.torch import load_file 

import torch
import torch.nn as nn

sys.path.append(str(Path(__file__).parent.parent.parent)) # src as root
# code from https://github.com/HJYao00/DenseConnector/blob/main/dc/model/multimodal_projector/dense_connector.py
from model.multimodal_projector.builder import build_vision_projector

def parse_args():
    parser = argparse.ArgumentParser(description='Extract MMProjector weights')
    parser.add_argument('--model_path', type=str, help='model folder')
    parser.add_argument('--output', type=str, help='output file')
    parser.add_argument('--mm_projector_type', type=str, default='mlp2x_gelu', help='type of mm_projector')
    parser.add_argument('--mm_hidden_size', type=int, default=3456, help='hidden size of mm_projector')
    parser.add_argument('--hidden_size', type=int, default=5120, help='hidden size of mm_projector', choices=[4096, 5120])
    args = parser.parse_args()
    return args

if __name__ == '__main__':
    args = parse_args()

    # 7b then hidden_size 4096, 13b then hidden_size 5120
    if '7b' in args.model_path:
        expected_hidden_size = 4096
    elif '13b' in args.model_path:
        expected_hidden_size = 5120
    else:
        raise ValueError("Invalid model_path: must contain '7b' or '13b'.")
    assert args.hidden_size == expected_hidden_size, f"hidden_size must be {expected_hidden_size} for {args.model_path}"
    print(f"Using {args.model_path} with hidden_size={args.hidden_size}")

    keys_to_match = ['mm_projector']
    ckpt_to_key = defaultdict(list)
    try:
        model_indices = json.load(open(os.path.join(args.model_path, 'model.safetensors.index.json')))
        for k, v in model_indices['weight_map'].items():
            if any(key_match in k for key_match in keys_to_match):
                ckpt_to_key[v].append(k)
    except FileNotFoundError:
        # Smaller models or model checkpoints saved by DeepSpeed.
        v = 'pytorch_model.bin'
        for k in torch.load(os.path.join(args.model_path, v), map_location='cpu').keys():
            if any(key_match in k for key_match in keys_to_match):
                ckpt_to_key[v].append(k)

    loaded_weights = {}

    for ckpt_name, weight_keys in ckpt_to_key.items():
        # use torch.load if binary file (.bin), use load_file if safetensors
        load_name = os.path.join(args.model_path, ckpt_name)
        if load_name.endswith('.bin'):
            ckpt = torch.load(load_name, map_location='cpu')
        else:
            ckpt = load_file(load_name)
        for k in weight_keys:
            loaded_weights[k] = ckpt[k]

    torch.save(loaded_weights, args.output)
    print("Saved mm_projector.bin to", args.output)

    # check if the saved mm_projector.bin is the same as the mm_projector in the model
    print("Build mm_projector model and Load the saved mm_projector.bin to check weights")
    clip_mm_projector = build_vision_projector(args)

    pretrain_mm_mlp_adapter = args.output
    if pretrain_mm_mlp_adapter is not None:
        mm_projector_weights = torch.load(pretrain_mm_mlp_adapter, map_location='cpu', weights_only=True)
        def get_w(weights, keyword):
            return {k.split(keyword + '.')[1]: v for k, v in weights.items() if keyword in k}
        clip_mm_projector.load_state_dict(get_w(mm_projector_weights, 'mm_projector'))

    # dtype should be the same
    # compare = clip_mm_projector.state_dict()["weight"]=get_w(mm_projector_weights, 'mm_projector')
    # print({key: compare[key].all() for key in compare})
    saved_weights = clip_mm_projector.state_dict()
    model_weights = get_w(mm_projector_weights, 'mm_projector')
    for k in saved_weights:
        assert torch.equal(saved_weights[k], model_weights[k]), f"Weight mismatch for {k}"
        print(f"weight match for {k}")
    print("Done")