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

# from minigpt4.datasets.datasets.caption_datasets import COCOCaptionEVaLDataset

def list_of_str(arg):
    return list(map(str, arg.split(',')))

parser = eval_parser()
parser.add_argument("--dataset", type=list_of_str, default='caption', help="dataset to evaluate")
parser.add_argument("--res", type=float, default=100.0, help="resolution used in refcoco")
parser.add_argument("--resample", action='store_true', help="resolution used in refcoco")
args = parser.parse_args()

cfg = Config(args)

model, vis_processor = init_model(args)
model.eval()
CONV_VISION = CONV_VISION_minigptv2
conv_temp = CONV_VISION.copy()
conv_temp.system = ""

model.eval()
save_path = cfg.run_cfg.save_path

# eval_file_path = cfg.evaluation_datasets_cfg[dataset]["eval_file_path"]
img_path = "/mnt/nvme1/suyuejiao/Final_rgbd_dataset/RGB/"
batch_size = 10
max_new_tokens = 50

class COCOCaptionEVaLDataset():
    def __init__(self, vis_processor):
        """
        vis_root (string): Root directory of images (e.g. coco/images/)
        ann_root (string): directory to store the annotation file
        """
        super().__init__()
        self.vis_processor = vis_processor
        self.img_ids = {}
        n = 0
        image_folder = "/mnt/nvme1/suyuejiao/Final_rgbd_dataset/RGB/"
        self.file_list = os.listdir(image_folder)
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
        # print(self.file_list)
    def __getitem__(self, index):
        img_file = self.file_list[index]
        self.vis_root = '/mnt/nvme1/suyuejiao/Final_rgbd_dataset/RGB/'
        image_path = os.path.join(self.vis_root, img_file)
        image = Image.open(image_path).convert("RGB")
        image = self.vis_processor(image)
        # print(image)
        instruction = random.choice(self.instruction_pool)
        # print("1",instruction)
        instruction = "<Img><ImageHere></Img> [caption] {} ".format(instruction)
        # print("2",instruction)

        instruction = f"[caption] Can you briefly explain what you see about the interaction between hands and objects in the image?"

        return image,instruction,img_file
    def __len__(self):
        return len(self.file_list)


data = COCOCaptionEVaLDataset(vis_processor)
# print(data)
eval_dataloader = DataLoader(data, batch_size=batch_size, shuffle=False)
# print(len(eval_dataloader))
# for batch_data, batch_labels in eval_dataloader:
#     print(batch_data,batch_labels)
minigpt4_predict = defaultdict(list)

results = dict()
dict_list = []
for images, questions,img_path in tqdm(eval_dataloader):
        print("img",images)
        print("ques",questions)
        # image = eval_dataloader[images]
        # questions = eval_dataloader[questions]
        texts = prepare_texts(questions, conv_temp)  # warp the texts with conversation template
        print("Text",texts)
        answers = model.generate(images, texts, max_new_tokens=max_new_tokens, do_sample=False)
        print("AAAAAAAAAA",answers)
        # raise KeyError
        for answer, img_id, question in zip(answers, img_path, questions):
                answer_old = answer
                answer = answer.replace("<unk>","").replace(" ","").strip()
                results['image'] = img_id
                results['caption_bf'] = answer_old
                results['caption'] = answer
                dict_list.append(results)
                results = {}
with open("/mnt/nvme1/suyuejiao/Final_rgbd_dataset/dataset_generator/caption/caption_minigptv_2.json",'a') as f:
    json.dump(dict_list, f)
        
        
# file_save_path = "/mnt/nvme1/suyuejiao/Final_rgbd_dataset/MiniGPT-4/results/"
# with open(file_save_path,'w') as f:
#     json.dump(minigpt4_predict, f)
