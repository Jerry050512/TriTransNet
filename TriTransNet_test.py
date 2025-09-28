import torch
import torch.nn.functional as F
import sys
sys.path.append('./models')
import numpy as np
import os, argparse
import cv2
from models.TriTransNet import TriTransNet
from data import test_dataset
from options import config


parser = argparse.ArgumentParser()
parser.add_argument('--testsize', type=int, default=256, help='testing size')
parser.add_argument('--gpu_id', type=str, default='0', help='select gpu id')
parser.add_argument('--model_path', type=str, default='/hy-tmp/output/checkpoint.pth', help='path to model file')
opt = parser.parse_args()

#set device for test
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


model = TriTransNet()
model.load_state_dict(torch.load(opt.model_path, map_location=device))
model.to(device)
model.eval()

save_path = os.path.join(config.save_path, 'predictions')
if not os.path.exists(save_path):
    os.makedirs(save_path)

image_root = config.test_rgb_root
depth_root = config.test_depth_root
test_loader = test_dataset(image_root, None, depth_root, opt.testsize)

for i in range(test_loader.size):
    image, _, depth, name, image_for_post = test_loader.load_data()

    original_size = (image_for_post.shape[1], image_for_post.shape[0])

    image = image.to(device)
    depth = depth.to(device)

    res,_,_,_ = model(image,depth)

    res = F.upsample(res, size=original_size, mode='bilinear', align_corners=False)
    res = res.sigmoid().data.cpu().numpy().squeeze()
    res = (res - res.min()) / (res.max() - res.min() + 1e-8)

    output_path = os.path.join(save_path, name)
    print('save img to: ', output_path)
    cv2.imwrite(output_path, res * 255)

print('Test Done!')