#!/usr/bin/env python
# -*- coding: utf-8 -*-
'''
@File    :   model.py
@Time    :   2024/01/14 18:25:30
@Author  :   Weihao Xia 
@Version :   2.0
@Desc    :   None
'''

from functools import partial
from transformers import CLIPVisionModel, AutoProcessor

import torch
from torch import nn
from torchvision import transforms

from model.perceiver import PerceiverResampler
from model.mm_utils import SigLipVisionModel

# ------------------------------
# Vision Encoders: for LLaVA, Matryoshka-MM(M3), MMVP
# ------------------------------

class VisionEncoder(nn.Module):
    def __init__(self, vision_tower='clip', img_size=224):
        super().__init__()
        self.vision_tower = vision_tower
        self.img_size = (img_size, img_size)  
        if vision_tower == 'clip':
            clip_pretrained = 'openai/clip-vit-large-patch14-336' if img_size == 336 else 'openai/clip-vit-large-patch14'
            self.model = CLIPVisionModel.from_pretrained(clip_pretrained)
        elif vision_tower == 'dino':
            self.model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14') 
        else:
            raise ValueError(f'Unsupported vision tower: {vision_tower}')
        
        # image_processor = CLIPImageProcessor.from_pretrained(vision_tower_name) # same as below
        self.preproc = transforms.Compose([
            transforms.Resize(size=self.img_size[0], interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
            transforms.CenterCrop(size=self.img_size),
            # transforms.ToTensor(), # only for debug
            transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711))
        ])

        for param in self.model.parameters():
            param.requires_grad = False
            # param.data = param.data.half()

    def encode_image(self, x):
    
        x = self.preproc(x)

        if self.vision_tower == 'clip':  # CLIP
            image_forward_out = self.model(x, output_hidden_states=True)
            select_layer = -2
            select_hidden_state = image_forward_out.hidden_states[select_layer]

        elif self.vision_tower == 'dino': # DINO
            image_forward_out = self.model.forward_features(x)
            select_hidden_state = image_forward_out["x_prenorm"] 

        image_feats = select_hidden_state[:, 1:] 

        return image_feats

# ------------------------------
# Vision Encoders: for DenseConnector (DC)
# ------------------------------

class VisionEncoderDC(nn.Module):
    def __init__(self, vision_tower='siglip', img_size=384):
        super().__init__()
        self.vision_tower = vision_tower
        if vision_tower == 'siglip':
            model = 'google/siglip-so400m-patch14-384'
            self.model = SigLipVisionModel.from_pretrained(model)
        else:
            raise ValueError(f'Unsupported vision tower: {vision_tower}')

        # resize is important
        self.preproc = transforms.Compose([
            transforms.Resize(size=img_size, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
            transforms.CenterCrop(size=(img_size, img_size)),
        ])
        
        for param in self.model.parameters():
            param.requires_grad = False

    def encode_image(self, x):

        x = self.preproc(x)

        if self.vision_tower == 'siglip': # SigLip
            image_forward_outs = self.model(x, output_hidden_states=True)
            select_layer = -1
            image_features = image_forward_outs.hidden_states[select_layer] # torch.Size([1, 729, 1152])
            assert image_features.shape[-2] == 729
            
        return image_features, image_forward_outs

# ------------------------------
# Brain Encoders
# ------------------------------
class Perceiver(nn.Module):
    def __init__(self, patch_embed_dim=1024, hidden_size=4096, num_latents=256):
        super().__init__()
    
        self.ln_vision = nn.LayerNorm(patch_embed_dim)
        self.llm_proj = nn.Linear(
            patch_embed_dim, hidden_size
        )

        self.perceiver = PerceiverResampler(
            dim = patch_embed_dim,
            dim_head = 96,
            depth = 6,
            heads = 16,
            num_latents = num_latents,
            num_media_embeds = 1
        )

    def forward(self, image_features):
        image_features = self.ln_vision(image_features)
        inputs_llm = self.perceiver(image_features)
        return self.llm_proj(inputs_llm)

# brain encoder for corss-subject training and inference
class BrainX(nn.Module):
    def __init__(self, hidden_dim=1024, out_dim=1024, num_latents=256, use_token=False, use_norm=False, act_first=False):
        super().__init__()
        self.subs = [1, 2, 5, 7]
        self.num_voxels = {1: 15724, 2: 14278, 3: 15226, 4: 13153, 5: 13039, 6: 17907, 7: 12682, 8: 14386}
        self.use_token = use_token

        norm_func = partial(nn.LayerNorm, normalized_shape=num_latents)
        act_fn = nn.GELU
        act_and_norm = (act_fn, norm_func) if act_first else (norm_func, act_fn)

        self.lin1 = nn.ModuleDict()
        self.lin2 = nn.ModuleDict()
        self.token = nn.ParameterDict()
        for sub in self.subs:
            if not use_norm:
                self.lin1[f'fmri{sub}']  = nn.Linear(1, num_latents)
            else:
                self.lin1[f'fmri{sub}'] = nn.Sequential(
                    nn.Linear(1, num_latents),
                    *[item() for item in act_and_norm],
                    nn.Dropout(0.5),
                    )
            self.lin2[f'fmri{sub}']  = nn.Linear(self.num_voxels.get(sub), hidden_dim)

            if self.use_token:            
                self.token[f'fmri{sub}'] = nn.Parameter(
                    torch.empty([1, 5, hidden_dim])) # learnable tokens dim=5
                nn.init.normal_(self.token[f'fmri{sub}'], std=0.02) 

        self.perceiver = Perceiver(patch_embed_dim=hidden_dim, hidden_size=out_dim, num_latents=num_latents)          

    def forward(self, x, modal='fmri1'):
        x = x.unsqueeze(1)
        x = x.transpose(1, 2)
        x = self.lin1[modal](x)
        
        x = x.transpose(1, 2)
        x = self.lin2[modal](x)
        if self.use_token:
            token = self.token[modal].repeat(x.size(0), 1, 1)
            x = torch.cat([x, token], dim=1)
        x = self.perceiver(x)
        return x

# new: brain encoder for cross-subject training, adaptation, and inference
class BrainX2(nn.Module):
    def __init__(self, hidden_dim=1024, out_dim=1024, num_latents=256):
        super().__init__()
        subs = list(range(1, 9))
        num_voxels = {1: 15724, 2: 14278, 3: 15226, 4: 13153, 5: 13039, 6: 17907, 7: 12682, 8: 14386}

        self.lin1 = nn.ModuleDict()
        self.lin2 = nn.ModuleDict()
        for sub in subs:
            self.lin1[f'fmri{sub}']  = nn.Linear(1, num_latents)
            self.lin2[f'fmri{sub}']  = nn.Linear(num_voxels.get(sub), hidden_dim)

        self.perceiver = Perceiver(patch_embed_dim=hidden_dim, hidden_size=out_dim, num_latents=num_latents)          

    def forward(self, x, modal='fmri1'):
        # x = x.unsqueeze(1) # for mindeye2; uncomment if using mindeye data
        x = x.unsqueeze(1) if x.dim() == 2 else x
        x = x.transpose(1, 2)
        x = self.lin1[modal](x)
        
        x = x.transpose(1, 2)
        x = self.lin2[modal](x)
        x = self.perceiver(x)
        return x