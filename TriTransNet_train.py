import os
import torch
import torch.nn.functional as F
import sys

sys.path.append('./models')
import numpy as np
from datetime import datetime
from models.TriTransNet import TriTransNet
from data import get_loader
from utils import clip_gradient, adjust_lr
import logging
import torch.backends.cudnn as cudnn
from options import config


# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

if torch.cuda.is_available():
    cudnn.benchmark = True


model = TriTransNet()
model.to(device)

if (config.load is not None):
    model.load_state_dict(torch.load(config.load, map_location=device))
    print('load model from ', config.load)

params = model.parameters()
optimizer = torch.optim.Adam(params, config.lr)

image_root = config.rgb_root
gt_root = config.gt_root
depth_root = config.depth_root
save_path = config.save_path

if not os.path.exists(save_path):
    os.makedirs(save_path)


print('load data...')
train_loader = get_loader(image_root, gt_root, depth_root, batchsize=config.batchsize, trainsize=config.trainsize)
total_step = len(train_loader)

logging.basicConfig(filename=os.path.join(save_path, 'result.log'), format='[%(asctime)s-%(filename)s-%(levelname)s:%(message)s]',
                    level=logging.INFO, filemode='a', datefmt='%Y-%m-%d %I:%M:%S %p')
logging.info("TransformerNet-Train")
logging.info("Config")
logging.info(
    'epoch:{};lr:{};batchsize:{};trainsize:{};clip:{};decay_rate:{};load:{};save_path:{};decay_epoch:{}'.format(
        config.epoch, config.lr, config.batchsize, config.trainsize, config.clip, config.decay_rate, config.load,
        save_path, config.decay_epoch))


def structure_loss(pred, mask):
    weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduce='none')
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

    pred = torch.sigmoid(pred)
    inter = ((pred * mask) * weit).sum(dim=(2, 3))
    union = ((pred + mask) * weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1) / (union - inter + 1)
    return (wbce + wiou).mean()

step = 0

def train(train_loader, model, optimizer, epoch, save_path):
    global step
    model.train()
    loss_all = 0
    epoch_step = 0
    try:
        for i, (images, gts, depths) in enumerate(train_loader, start=1):
            optimizer.zero_grad()

            images = images.to(device)
            gts = gts.to(device)
            depths = depths.to(device)

            s1, s2, s3, s4 = model(images, depths)
            loss1 = structure_loss(s1, gts)
            loss2 = structure_loss(s2, gts)
            loss3 = structure_loss(s3, gts)
            loss4 = structure_loss(s4, gts)
            loss = loss1 + loss2 + loss3 + loss4

            loss.backward()

            clip_gradient(optimizer, config.clip)
            optimizer.step()
            step += 1
            epoch_step += 1
            loss_all += loss.data
            if i % 100 == 0 or i == total_step or i == 1:
                print(
                    '{} Epoch [{:03d}/{:03d}], Step [{:04d}/{:04d}], Loss1: {:.4f} Loss2: {:0.4f} Loss3: {:.4f} Loss4: {:.4f}'.
                    format(datetime.now(), epoch, config.epoch, i, total_step, loss1.data, loss2.data, loss3.data,
                           loss4.data))
                logging.info(
                    '#TRAIN#:Epoch [{:03d}/{:03d}], Step [{:04d}/{:04d}], Loss1: {:.4f} Loss2: {:.4f} Loss3: {:.4f} Loss4: {:.4f}'.
                    format(epoch, config.epoch, i, total_step, loss1.data, loss2.data, loss3.data, loss4.data))

        loss_all /= epoch_step
        logging.info('#TRAIN#:Epoch [{:03d}/{:03d}], Loss_AVG: {:.4f}'.format(epoch, config.epoch, loss_all))
        if (epoch) % 5 == 0:
            torch.save(model.state_dict(), os.path.join(save_path, 'checkpoint.pth'))
    except KeyboardInterrupt:
        print('Keyboard Interrupt: save model and exit.')
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        torch.save(model.state_dict(), os.path.join(save_path, 'checkpoint.pth'))
        print('save checkpoints successfully!')
        raise


if __name__ == '__main__':
    print("Start train...")
    for epoch in range(1, config.epoch):
        cur_lr = adjust_lr(optimizer, config.lr, epoch, config.decay_rate, config.decay_epoch)
        train(train_loader, model, optimizer, epoch, save_path)
