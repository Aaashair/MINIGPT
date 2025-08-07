import os
import re
import json
import argparse
from collections import defaultdict
import random
import numpy as np
from PIL import Image
from tqdm import tqdm
import torch
from torch.utils.data import DataLoader
from minigpt4.common.config import Config
from minigpt4.common.eval_utils import prepare_texts, init_model, eval_parser, computeIoU, prepare_texts_my
from minigpt4.conversation.conversation import CONV_VISION_minigptv2
import cv2
import os.path as osp
import copy
import functools
import gc
import logging
import pickle
from collections.abc import Mapping
from torch.utils.data import Dataset
from typing import Any, Callable, List, Optional, Sequence, Tuple, Union,Dict,Iterable
import numpy as np
import os
import json
import torch
from torchvision import transforms
from tqdm import tqdm
from collections import OrderedDict
from torch.utils.data.dataloader import default_collate
from PIL import Image
import random
from torchvision.transforms.functional import InterpolationMode
import copy
from PIL import Image, ImageDraw, ImageFont

from minigpt4.datasets.datasets.add_ego_inter_dataset import EgoInterDataset


def list_of_str(arg):
    return list(map(str, arg.split(',')))

def eval_parser():
    parser = argparse.ArgumentParser(description="Demo")
    parser.add_argument("--cfg-path", required=True, help="path to configuration file.")
    parser.add_argument("--name", type=str, default='A2', help="evaluation name")
    parser.add_argument("--ckpt", type=str, help="path to configuration file.")
    parser.add_argument("--eval_opt", type=str, default='all', help="path to configuration file.")
    parser.add_argument("--max_new_tokens", type=int, default=10, help="max number of generated tokens")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lora_r", type=int, default=64, help="lora rank of the model")
    parser.add_argument("--lora_alpha", type=int, default=16, help="lora alpha")
    parser.add_argument(
        "--options",
        nargs="+",
        help="override some settings in the used config, the key-value pair "
             "in xxx=yyy format will be merged into config file (deprecate), "
             "change to --cfg-options instead.",
    )
    return parser

parser = eval_parser()
parser.add_argument("--dataset", type=list_of_str, default='caption', help="dataset to evaluate")
parser.add_argument("--res", type=float, default=100.0, help="resolution used in refcoco")
parser.add_argument("--resample", action='store_true', help="resolution used in refcoco")
args = parser.parse_args()

cfg = Config(args)

model, vis_processor,text_processor = init_model(args)
model.eval()
CONV_VISION = CONV_VISION_minigptv2
conv_temp = CONV_VISION.copy()
conv_temp.system = ""

model.eval()
save_path = cfg.run_cfg.save_path


batch_size = 1
max_new_tokens = 50
dt = EgoInterDataset(vis_processor=vis_processor, text_processor=text_processor, 
                        vis_root="/mnt/nvme1/suyuejiao/Final_rgbd_dataset/RGB/",
                         ann_paths="/mnt/nvme1/suyuejiao/Final_rgbd_dataset/small_EGOINTER/test",
                         depth_folder="/mnt/nvme1/suyuejiao/Final_rgbd_dataset/depth/",
                         mask_folder="/mnt/nvme1/suyuejiao/Final_rgbd_dataset/mask/")
val_loader = DataLoader(dt, batch_size=batch_size, shuffle=True)
    

save_mask_path = '/mnt/nvme1/suyuejiao/Final_rgbd_dataset/MiniGPT-4/ckpt_save_path/pred_mask/'
save_depth_path = '/mnt/nvme1/suyuejiao/Final_rgbd_dataset/MiniGPT-4/ckpt_save_path/pred_depth/'
output_json = '/mnt/nvme1/suyuejiao/Final_rgbd_dataset/MiniGPT-4/ckpt_save_path/20241112225/result/output_test.json'
results = dict()
dict_list = []
m_query = []
c_query = []
m_caption = []
c_caption = []
mae_depth = []
cls_acc = []
ciou = []
i = 0

import nltk
from nltk.translate import meteor_score
nltk.download('punkt')
nltk.download('wordnet')  
nltk.download('omw-1.4')
nltk.download('punkt_tab')
def calculate_meteor_for_lists(A, B):
    meteor_scores = []
    min_length = min(len(A), len(B))
    for i in range(min_length):
        if A[i]:
            tokenized_hypothesis = nltk.word_tokenize(B[i]) 
            tokenized_reference = nltk.word_tokenize(A[i])   
            
            score = meteor_score.meteor_score([tokenized_reference], tokenized_hypothesis)
            meteor_scores.append(score)
        else:
            meteor_scores.append(0)
    final_meteor = sum(meteor_scores)/len(meteor_scores)
    return final_meteor

from pycocoevalcap.cider.cider import Cider
def calculate_cider_for_lists(pred, gt):
    ref = {}
    ref_gt = {}
    for index, item in enumerate(pred, start=1):
        ref[str(index)] = [item] 
    for index, item in enumerate(gt, start=1):
        ref_gt[str(index)] = [item] 
    for key in ref.keys():
        if ref[key]=='':
            ref[key] = 'none'
        if ref_gt[key]=='':
            ref_gt[key] = 'none'
        if ref[key] == 'none' and ref_gt[key]=='':
            score = 10.0
        else:
            cider_scorer = Cider()  
            score, _ = cider_scorer.compute_score(ref, ref_gt)
    return score

def calculate_mae(depth_map1, depth_map2):
    if len(depth_map1.shape) == 2 and len(depth_map2.shape)==3:
        depth_map1 = depth_map1.unsqueeze()
    if len(depth_map1.shape) == 3 and len(depth_map2.shape)==2:
        depth_map2 = depth_map2.unsqueeze()
    if depth_map1.shape != depth_map2.shape:
        print(depth_map1.shape, depth_map2.shape)
        raise ValueError("different shape")
    mae = torch.mean(torch.abs(depth_map1 - depth_map2))
    return mae.item()

def calculate_iou(mask, ground_truth, num_classes=4):
  
    if mask.shape != ground_truth.shape:
        raise ValueError("shape")
    iou = []
    for cls in range(num_classes):
        if torch.sum(ground_truth==cls).item()==0:
            pass
        else:
            intersection = torch.sum((mask == cls) & (ground_truth == cls)).item()
            union = torch.sum((mask == cls) | (ground_truth == cls)).item()
            iou_cls = intersection / (union + 1e-6) 
        iou.append(iou_cls)
    iou_final = sum(iou)/len(iou)
    return iou_final

import numpy as np
import matplotlib.pyplot as plt

sample_list = ["ZY20210800003_H3_C3_N40_S279_s04_T2_00029.jpg",
"ZY20210800002_H2_C17_N08_S356_s01_T1_00034.jpg",
"ZY20210800002_H2_C17_N09_S152_s03_T1_00051.jpg",
"ZY20210800002_H2_C13_N25_S189_s05_T4_00070.jpg"
]
output_txt = '/mnt/nvme1/suyuejiao/Final_rgbd_dataset/msk_pred_3.txt'
print(len(val_loader))

sample_list_ = []
for x in sample_list:
    name = x.split('\\')[-1].split('.')[0]
    # print(name)
    sample_list_.append(name)

for batch_data in val_loader:
    img_paths = batch_data['image_path']
    images = batch_data['image']
    ori_shapes = batch_data['ori_shape']
    caption_answers = batch_data['answer']
    instruction_inputs = batch_data['instruction_input']
    with_masks = batch_data['with_mask']
    vqa_querys = batch_data['vqa_query']
    vqa_answers = batch_data['vqa_answer']
    depth = batch_data['depth']
    mask = batch_data['mask']

    filename = img_paths[0].split('/')[-1].split('.')[0]
    
    if filename in sample_list_:
        print(True)
        # print(img_path, image, ori_shape, caption_answer, instruction_input, with_mask, vqa_query, vqa_answer)
        vqa_querys = prepare_texts_my(vqa_querys, conv_temp)  # warp the texts with conversation template
        instruction_inputs = prepare_texts_my(instruction_inputs, conv_temp) 
        # print(vqa_querys, instruction_inputs)

        answers = model.generate(images, instruction_inputs,vqa_querys, img_paths, max_new_tokens=max_new_tokens, do_sample=False)
        # print(answers)

        query_pred_answer = answers['answer_vqa']
        caption_pred_answer = answers['answer_caption']
        query_gt = vqa_answers
        caption_gt = caption_answers

        with open("/mnt/nvme1/suyuejiao/Final_rgbd_dataset/MiniGPT-4/results/20241118162/0/output_val_0.json",'a') as f:
            print(img_paths,vqa_querys,query_pred_answer,caption_pred_answer,query_gt,caption_gt,file=f)
        
        # ===mask====
        mask_pred = answers['mask']
        mask_pred = torch.argmax(mask_pred, dim=1)
        mask_pred = mask_pred.squeeze()
        mask_pred = mask_pred.cpu()
        print(np.unique(np.uint8(np.array(mask_pred))))

        
        # vis
        image_path = '/mnt/nvme1/suyuejiao/Final_rgbd_dataset/RGB/'+filename+'.jpg'
        image = np.array(Image.open(image_path)).squeeze()
        import shutil
        shutil.copy(image_path,'/mnt/nvme1/suyuejiao/Final_rgbd_dataset/MiniGPT-4/results/20241118162/0/rgb/'+filename+'.jpg')
        colored_image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        colored_image[mask_pred == 1] = [255, 0, 0]  # Red
        colored_image[mask_pred == 2] = [0, 255, 0]  # Green
        colored_image[mask_pred == 3] = [0, 0, 255]  # Blue
        colored_image = Image.fromarray(np.uint8(colored_image))
        colored_image.save('/mnt/nvme1/suyuejiao/Final_rgbd_dataset/MiniGPT-4/results/20241118162/0/vis/'+filename+'.jpg')
        # vis = image * (1 - 0.4) + colored_image * 0.4
        # from skimage.io import imsave
        # imsave('/mnt/nvme1/suyuejiao/Final_rgbd_dataset/MiniGPT-4/results/20241118162/0/vis/'+filename+'.jpg', vis.astype(np.uint8))

        mask_gt = mask
        print(mask_gt.shape)
        mask_gt = np.array(np.uint8(mask_gt.squeeze().cpu()))
        print(np.unique(mask_gt))
        colored_image_gt = np.zeros((1080, 1920, 3), dtype=np.uint8)
        colored_image_gt[mask_gt == 1] = [255, 0, 0]  # Red
        colored_image_gt[mask_gt == 2] = [0, 255, 0]  # Green
        colored_image_gt[mask_gt == 3] = [0, 0, 255]  # Blue
        colored_image_gt = Image.fromarray(np.uint8(colored_image_gt))
        colored_image_gt.save('/mnt/nvme1/suyuejiao/Final_rgbd_dataset/MiniGPT-4/results/20241118162/0/vis_gt/'+filename+'.jpg')
        # vis = image * (1 - 0.4) + colored_image_gt * 0.4
        # from skimage.io import imsave
        # imsave('/mnt/nvme1/suyuejiao/Final_rgbd_dataset/MiniGPT-4/results/20241118162/0/vis_gt/'+filename+'.jpg', vis.astype(np.uint8))

       






