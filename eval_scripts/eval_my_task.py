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
from minigpt4.common.eval_utils import prepare_texts, init_model, eval_parser, computeIoU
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
from PIL import Image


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

# eval_file_path = cfg.evaluation_datasets_cfg[dataset]["eval_file_path"]


class EgoQADataset(Dataset):
    def __init__(self, vis_processor=None, text_processor=None, vis_root=None, ann_paths=None):
        """
        vis_root (string): Root directory of images (e.g. coco/images/)
        ann_root (string): directory to store the annotation file
        """
        self.vis_root = vis_root
        self.qa_folder = ann_paths
        self.rgb_folder = "/mnt/nvme1/suyuejiao/Final_rgbd_dataset/RGB/"
        self.depth_folder = '/mnt/nvme1/suyuejiao/Final_rgbd_dataset/depth/'
        self.mask_folder = '/mnt/nvme1/suyuejiao/Final_rgbd_dataset/mask/'

        data_list = []
        for json_filename in os.listdir(self.qa_folder):
            data_info = dict()
            image_filaneme = json_filename.split('.')[0]
        
            data_info['img_path'] = os.path.join(self.rgb_folder, image_filaneme+'.jpg')  
            data_info['depth_path'] = os.path.join(self.depth_folder, image_filaneme+'.png')
            data_info['msk_path'] = os.path.join(self.mask_folder, image_filaneme+'.png')
            assert osp.isfile(data_info['img_path'])
            assert osp.isfile(data_info['depth_path'])
            assert osp.isfile(data_info['msk_path'])

            with open(os.path.join(self.qa_folder, json_filename), 'r') as json_file:
                json_data = json.load(json_file)
                for i in range(len(json_data)):
                    json_data_i = json_data[i]
                    data_info['masks_idx'] = json_data_i['masks_idx']
                    data_info['with_mask'] = json_data_i['with_mask']
                    data_info['caption'] = json_data_i['caption']
                    data_info['answer'] = json_data_i['answer']
                    data_info['tokens'] = json_data_i['tokens']
                    for j in range(len(json_data_i['questions'])):
                        question_j = json_data_i['questions'][j]
                        data_info['query'] = question_j['query']
                        data_info['is_sentence'] = question_j['is_sentence']
                        data_info['query_id'] = question_j['id']
                        data_list.append(data_info)

        self.annotation = data_list
    
        self.vis_processor = vis_processor
        self.text_processor = text_processor

        self.instruction_pool = [
            'Briefly describe the interaction between person and objects in this image.',
            'Provide a concise depiction of the interaction between hands and objects in this image.',
            'Present a short description of the interaction between hands and objects in this image.',
            'Summarize the interaction between hands and objects in this image in a few words.',
            'A short image caption of the interaction between hands and objects',
            'A short image description of the interaction between hands and objects',
            'A photo of the interaction between hands and objects',
            'An image that shows the interaction between hands and objects',
            'Write a short description for the image about the interaction between hands and objects. ',
            'Write a description for the interaction between hands and objects in this photo.',
            'Provide a description of what is presented of the interaction between hands and objects in the photo.',
            'Briefly describe the interaction between hands and objects of the image.',
            'Can you briefly explain what you see about the interaction between hands and objects in the image?'
        ]

        self._add_instance_ids()

        self.transform = transforms.Compose(
            [
                transforms.Resize(
                    (448,448),
                    interpolation=InterpolationMode.BICUBIC,
                ),
                transforms.ToTensor(),
            ]
        )
    
    def load_depth(self, item):
        """ get depth map from item['depth_path']=image path
        """
        depth_path = item['depth_path']
        depth_np = Image.open(depth_path)
        return depth_np
    
    def load_mask(self, max_class, item):
        """get label from json['masks']['points']
        Returns:
            dict, optional: The mapping from old classes in cls.METAINFO to
                new classes in self._metainfo
        """
        mask_path = item['msk_path']
        mask = Image.open(mask_path)
        mask = self.transform(mask)
        mask_np = np.array(mask.squeeze())
        mask_size = mask.shape #torch.Size([1, 448, 448])

        # print(mask_size)
        new_mask = np.zeros((max_class, mask_size[1], mask_size[2]))
        # print(new_mask.shape,new_mask[0].shape)
        id = 0
        for idx in item['masks_idx']:
            if idx != 0:
                position = (mask_np==idx)
                new_mask[id][position] = 1
            else:
                pass
            id = id + 1
        mask_ground_truth_labels = torch.argmax(torch.from_numpy(new_mask), dim=0)
        # print(mask_ground_truth_labels.shape)
        # raise KeyError
        return mask_ground_truth_labels

    def __getitem__(self, index):

        ann = self.annotation[index]
        # print(ann)
        img_file = ann["img_path"]
        image_path = os.path.join(self.vis_root, img_file)
        image = Image.open(image_path).convert("RGB")

        image = self.vis_processor(image)
        # print(image.shape)
        
        caption = ann['caption']
        # print(image)
        # print(caption)

        instruction = random.choice(self.instruction_pool)
        instruction = "<Img><ImageHere></Img> [caption] {} ".format(instruction)

        query = ann['query']
        query = "<Img><ImageHere></Img> [vqa] Based on the image, describe the things need to be segmented accorting to this question: {}".format(query)

        tokens = ann['tokens']
        final_token = tokens[0]
        for i in range(1,4):
            if tokens[i] != '':
                # print(tokens[i])
                final_token = final_token + ' and ' + tokens[i]
        # print(final_token)

        depth_img = self.load_depth(ann)
        # print("old d", torch.from_numpy(np.array(depth_img)).shape)    
        depth_img = self.transform(depth_img)
        # print("new d", depth_img.shape) 

        mask = self.load_mask(max_class=4,item=ann)
        # print("new mask",mask.shape)
        
        instruction = self.text_processor(instruction)
        query = self.text_processor(query)

        return {
            "img_path":image_path,
            "image": image,
            "answer": caption,
            "instruction_input": instruction,
            "with_mask": ann['with_mask'],
            "vqa_query": query,
            "vqa_answer": final_token,
            "depth": depth_img,
            "mask": mask
        }
    
    def __len__(self):
        return len(self.annotation)

    def collater(self, samples):
        return default_collate(samples)

    def set_processors(self, vis_processor, text_processor):
        self.vis_processor = vis_processor
        self.text_processor = text_processor

    def _add_instance_ids(self, key="instance_id"):
        for idx, ann in enumerate(self.annotation):
            ann[key] = idx
            if 'query_id' in ann.keys():
                del ann['query_id']
    
img_path = "/mnt/nvme1/suyuejiao/Final_rgbd_dataset/RGB/"
batch_size = 10
max_new_tokens = 50

save_mask_path = '/mnt/nvme1/suyuejiao/Final_rgbd_dataset/MiniGPT-4/ckpt_save_path/20241105091/pred_mask/'
save_depth_path = '/mnt/nvme1/suyuejiao/Final_rgbd_dataset/MiniGPT-4/ckpt_save_path/20241105091/pred_depth/'
data = EgoQADataset(vis_processor, text_processor=text_processor, vis_root="/mnt/nvme1/suyuejiao/Final_rgbd_dataset/RGB/",ann_paths="/mnt/nvme1/suyuejiao/Final_rgbd_dataset/qa_dataset/new_new_test/")
# print(data)
eval_dataloader = DataLoader(data, batch_size=1, shuffle=False)
# print(len(eval_dataloader))
# for batch_data, batch_labels in eval_dataloader:
#     print(batch_data,batch_labels)
minigpt4_predict = defaultdict(list)

import nltk
from nltk.translate import meteor_score

nltk.download('punkt')
nltk.download('wordnet')  
nltk.download('omw-1.4')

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


import torch

def calculate_mae(depth_map1, depth_map2):
    if depth_map1.shape != depth_map2.shape:
        raise ValueError("different shape")
    mae = torch.mean(torch.abs(depth_map1 - depth_map2))
    return mae.item() 

import torch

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
from pycocoevalcap.cider.cider import Cider

def calculate_cider_for_lists(A, B):
    min_length = min(len(A), len(B))
    cider_scorer = Cider()
    cider_scores = []
    for i in range(min_length):
        references = {i: [A[i]]}  
        hypotheses = {i: [B[i]]}  

        score, _ = cider_scorer.compute_score(references, hypotheses)
        cider_scores.append(score)

    final_cider = sum(cider_scores)/len(cider_scores)
    return final_cider



results = dict()
dict_list = []
i = 0
        
m_query = []
c_query = []
m_caption = []
c_caption = []
mae_depth = []
giou = []

for data in tqdm(eval_dataloader):
        # print("data",data)

        image = data['image']
        caption_gt = data['answer']
        instruction = data["instruction_input"]
        with_mask_gt = data["with_mask"]
        vqa_query = data['vqa_query']
        vqa_answer = data['vqa_answer']
        depth = data['depth']
        mask = data['mask']
        img_path = data['img_path']

        filename = img_path[0].split('/')[-1].split('.')[0] 


        vqa_query = prepare_texts(vqa_query, conv_temp)  # warp the texts with conversation template
        instruction = prepare_texts(instruction, conv_temp) 
        # print("vqa_query",vqa_query)
        answers = model.generate(image, instruction,vqa_query, max_new_tokens=max_new_tokens, do_sample=False)
        # print("#$@@$@$@$@$@",answers['answer_vqa'], answers['answer_caption'], answers['depth_pred'],\
        #       answers['with_mask_pred'], answers['mask_pred'])
        # print(img_path)

        query_pred_answer = answers['answer_vqa'] #['','','','']
        caption_pred_answer = answers['answer_caption'] #['']
        depth_pred = answers['depth_pred'] # torch.Size([1, 1, 448, 448])
        with_mask_cls_pred = answers['with_mask_pred'] #torch.Size([1, 1])
        mask_pred = answers['mask_pred'] #torch.Size([1, 4, 448, 448])
        
        bsz, c, h, w = mask_pred.shape
        
        mask_pred = torch.argmax(mask_pred.float(),dim=1)
        print(img_path,depth_pred.shape, with_mask_cls_pred.shape, mask_pred.shape)

        # save pred depth
        torch.set_printoptions(profile='full')
        print(depth_pred)
        depth_img = copy.deepcopy(depth_pred)
        depth_img = np.array(depth_img.squeeze().cpu())
        depth_img = depth_img/depth_img.max()*255
        print(depth_img)
        depth_img = depth_img.astype(np.uint8)
        print(depth_img)
        depth_img = Image.fromarray(depth_img*255)
        depth_img.save(save_depth_path+filename+'norm.png')
        
        #cv2.imwrite(save_depth_path+filename+'.png', depth_np)
        #cv2.imwrite(save_depth_path+filename+'norm.png', depth_array_normalized)
  

        query_gt_answer = data['vqa_answer']
        caption_gt_answer = data['answer']
        depth_gt = data['depth'] #torch.Size([1, 1, 448, 448])
        with_mask_cls_gt = data["with_mask"] #torch.Size([1])
        mask_gt = data['mask'] #torch.Size([1, 448, 448])
        print(img_path, depth_gt.shape, with_mask_cls_gt.shape, mask_gt.shape)
        


        METEOR_query = calculate_meteor_for_lists(query_pred_answer, query_gt_answer)
        # CIDEr_query = calculate_cider_for_lists(query_pred_answer,query_gt_answer)
        METEOR_caption = calculate_meteor_for_lists(caption_pred_answer, caption_gt_answer)
        CIDEr_caption = calculate_cider_for_lists(caption_pred_answer, caption_gt_answer)
        depth_gt = depth_gt.to(depth_pred.device)
        mae = calculate_mae(depth_pred, depth_gt)
        # acc = compute_metric_cls(with_mask_cls_pred, with_mask_cls_gt)
        mask_gt = mask_gt.to(mask_pred.device)
        mask_gt = mask_gt.squeeze(0)
        print(mask_pred.shape, mask_gt.shape)
        mask_pred = mask_pred.squeeze(0)
        iou = calculate_iou(mask_pred, mask_gt)
        
        this_dict = {}
        this_dict['img_path'] = img_path
        this_dict['vqa_answer'] = query_pred_answer
        this_dict['caption']=caption_pred_answer
        dict_list.append(this_dict)
        
        
        #depth_gt = depth_gt.squeeze().cpu().numpy()
        #depth_array_normalized = depth_gt/depth_gt.max()*255
        #cv2.imwrite(save_depth_path+filename+'g.png', depth_gt)
        #cv2.imwrite(save_depth_path+filename+'gnorm.png', depth_array_normalized)

        # print("=====results=======", METEOR_query,CIDEr_query, METEOR_caption,CIDEr_caption, mae, iou)
        
        m_query.append(METEOR_query)
        # c_query.append(CIDEr_query)
        m_caption.append(METEOR_caption)
        c_caption.append(CIDEr_caption)
        mae_depth.append(mae)
        giou.append(iou)
        i = i+1
  
        # for answer, instruction, vqa_query in zip(answers, instruction, vqa_query):
        #         answer_old = answer
        #         answer = answer.replace("<unk>","").replace(" ","").strip()
            
        #         results['vqa_old'] = answer_old
        #         results['vqa'] = answer
        #         dict_list.append(results)
        #         results = {}
METEOR_query_final = sum(m_query) / len(m_query)
# CIDEr_query_final = sum(c_query) / len(c_query)
METEOR_caption_final = sum(m_caption) / len(m_caption)
CIDEr_caption_final = sum(c_caption)/len(c_caption)
mae_final = sum(mae_depth) / len(mae_depth)
giou_final = sum(giou) / len(giou)

with open("/mnt/nvme1/suyuejiao/Final_rgbd_dataset/MiniGPT-4/ckpt_save_path/20241105091/result/result_metrics.txt", 'a') as f:
    print(m_query, file=f)
    print(m_caption, file=f)
    print(mae_depth, file=f)
    print(giou,file=f)
    print("METEOR_query_final", METEOR_query_final, file=f)
    # print("CIDEr_query_final",CIDEr_query_final, file=f)
    print("METEOR_caption_final", METEOR_caption_final, file=f)
    print("CIDEr_caption_final", CIDEr_caption_final, file=f)
    print("mae_final", mae_final, file=f)
    print("giou_final", giou_final, file=f)

    

with open("/mnt/nvme1/suyuejiao/Final_rgbd_dataset/MiniGPT-4/ckpt_save_path/20241105091/result/quesy_test.json",'a') as f:
    json.dump(dict_list, f)