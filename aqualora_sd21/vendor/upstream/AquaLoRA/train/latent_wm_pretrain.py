import sys
sys.path.append("../")
import os
import random
from pathlib import Path
import glob
import PIL
from PIL import Image
from tqdm.auto import tqdm
import numpy as np
import argparse

import torch
import torch.nn.functional as F
import torchvision.transforms as T
import torch.utils.checkpoint
import torch.nn as nn
from torch.utils.data import Dataset
from torchvision import transforms
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from torch.utils.tensorboard import SummaryWriter

import transformers
import diffusers
from diffusers import (
    AutoencoderKL,
    DDPMScheduler,
    DiffusionPipeline,
    UNet2DConditionModel,
)
import lpips

from utils.models import *
from utils.misc import torch_to_pil
from utils.noise_layers.noiser import Noiser
import torchsummary

WINDOW_SIZE = 32
KERNEL = torch.ones((1, 1, WINDOW_SIZE, WINDOW_SIZE), dtype=torch.float32) / (WINDOW_SIZE**2)

def PRVL_loss(img1, img2):
    global KERNEL
    diff = torch.abs(img1 - img2)
    diff_combined = torch.mean(diff, dim=1, keepdim=True)
    if KERNEL.device != diff_combined.device:
        KERNEL = KERNEL.to(diff_combined.device)
    diff_sum = F.conv2d(diff_combined, KERNEL, padding=WINDOW_SIZE//2).squeeze(0) # [1, 513, 513]
    max_diff = torch.max(diff_sum)
    return max_diff

def base_augment(image):
    if random.random() > 0.5:
        image = torch.flip(image, dims=[-1])
    image = torch.rot90(image, k=random.randint(0, 3), dims=[-2, -1])
    return image

class traindataset(Dataset):
    def __init__(self, root, random_aug=True):
        self.root = root
        self.image_files = sorted(glob.glob(root + "/*.png") + glob.glob(root + "/*.jpg"))
        self.random_aug = random_aug

    def __len__(self):
        return len(self.image_files)

    def process(self, image):
        if not image.mode == "RGB":
            image = image.convert("RGB")
        image = image.resize((512, 512), resample=PIL.Image.Resampling.BICUBIC)
        image = np.array(image).astype(np.uint8)
        image = (image / 127.5 - 1.0).astype(np.float32)
        image = torch.from_numpy(image).permute(2, 0, 1)
        if self.random_aug and random.random() > 0.5:
            image = base_augment(image)
        return image

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        image = Image.open(img_name)
        image = self.process(image)
        return image


def main(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    dataset = traindataset(args.dataset, args.random_aug)
    # A zero-worker loader lets a rolling checkpoint resume the exact next
    # sample and Python augmentation RNG state without worker prefetch drift.
    def loader_for(indices, epoch):
        return torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, sampler=indices,
                                           num_workers=0, pin_memory=True, drop_last=True,
                                           generator=torch.Generator().manual_seed(args.seed + epoch))

    vae = AutoencoderKL.from_pretrained(args.pretrained_model_name_or_path, subfolder="vae")
    vae = vae.cuda()
    # Freeze vae and unet
    vae.requires_grad_(False)

    def decode_latents(latents):
        # latents = 1 / vae.config.scaling_factor * latents
        image = vae.decode(latents).sample
        return image

    sec_encoder = SecretEncoder(args.bit_num).cuda()
    sec_decoder = SecretDecoder(output_size=args.bit_num).cuda()
    # get params size
    torchsummary.summary(sec_decoder, (3, 512, 512))
    
    loss_fn_alex = lpips.LPIPS(net='vgg').cuda()
    loss_fn_alex.requires_grad_(False)

    noise_config = ['Identity','Jpeg','CropandResize','GaussianBlur','GaussianNoise','ColorJitter']
    posibilities = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    noiser = Noiser(noise_config, posibilities, device='cuda')

    current_epoch = 0
    global_step = 0
    saved_order = None
    batch_offset = 0
    msgloss_10buffer = []
    warmup = args.warmup
    fixinit = args.fixinit

    optimizer = optim.AdamW([
        {'params': sec_encoder.parameters()},
        {'params': sec_decoder.parameters()}
    ], lr=args.lr, weight_decay=1e-4)
    scheduler = StepLR(optimizer, step_size=2, gamma=0.8)

    if args.resume_from_ckpt is not None:
        state = torch.load(args.resume_from_ckpt, map_location='cpu')
        required = {'sec_encoder', 'sec_decoder', 'optimizer', 'scheduler', 'rng_torch', 'rng_cuda',
                    'rng_python', 'rng_numpy', 'epoch', 'global_step', 'order', 'batch_offset',
                    'warmup', 'fixinit', 'msgloss_10buffer'}
        missing = required - set(state)
        if missing:
            raise RuntimeError(f"Checkpoint is weights-only or incomplete ({sorted(missing)}); exact Stage 1 resume is required")
        if state.get('identity_sha256') != args.run_identity:
            raise RuntimeError("Stage 1 resume checkpoint identity differs from current data/model/code protocol")
        sec_encoder.load_state_dict(state['sec_encoder'], strict=True)
        sec_decoder.load_state_dict(state['sec_decoder'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        current_epoch = int(state['epoch'])
        global_step = int(state['global_step'])
        saved_order = state['order']
        batch_offset = int(state['batch_offset'])
        warmup, fixinit = state['warmup'], state['fixinit']
        msgloss_10buffer = state['msgloss_10buffer']
        torch.set_rng_state(state['rng_torch'])
        torch.cuda.set_rng_state_all(state['rng_cuda'])
        random.setstate(state['rng_python'])
        np.random.set_state(state['rng_numpy'])

    writer = SummaryWriter(args.output_dir + '/logs')

    def gen_combined_latents(latents, wm_latent, scale=1.0):
        cornerfy_aug = random.choice([True, False, False, False]) # 1/4 chance to cornerfy_aug

        height, width = wm_latent.shape[2], wm_latent.shape[3]
        height_scale, width_scale = (random.uniform(1.0, 2.0), random.uniform(1.0, 2.0)) if cornerfy_aug else (1.0, 1.0)
        if cornerfy_aug:
            wm_template = F.interpolate(torch.zeros_like(latents), scale_factor=(height_scale, width_scale), mode='bilinear') if cornerfy_aug else latents
            wm_template[:,:,:height//2, :width//2] =  wm_latent[:,:,:height//2, :width//2]
            wm_template[:,:,:height//2, -width//2:] = wm_latent[:,:,:height//2, -width//2:]
            wm_template[:,:,-height//2:,:width//2] =  wm_latent[:,:,-height//2:,:width//2]
            wm_template[:,:,-height//2:,-width//2:] = wm_latent[:,:,-height//2:,-width//2:]
            wm_template = F.interpolate(wm_template, size=(height, width), mode='bilinear')
        else:
            wm_template = wm_latent

        watermarked_latents = latents + wm_template * scale
        return watermarked_latents

    steps_per_epoch = len(dataset) // args.batch_size
    all_iter = args.epochs * steps_per_epoch

    pbar = tqdm(total=all_iter)
    iterations = global_step

    zero_batch = torch.zeros(args.batch_size, 3, 512, 512).cuda()
    for epoch in range(current_epoch, args.epochs):
        sec_encoder.train()
        sec_decoder.train()
        order = saved_order if saved_order is not None else torch.randperm(len(dataset)).tolist()
        offset = batch_offset if saved_order is not None else 0
        saved_order = None
        batch_offset = 0
        epoch_indices = order[offset:steps_per_epoch * args.batch_size]
        train_loader = loader_for(epoch_indices, epoch)
        if epoch == current_epoch and offset > 0:
            # Keep the in-epoch moving loss buffer across resume; fresh epochs
            # begin with an empty buffer just as the released implementation.
            pass
        elif offset == 0:
            msgloss_10buffer = []
        for batch_idx, oimage in enumerate(train_loader, start=offset // args.batch_size):
            if fixinit:
                # use zero image when start training
                oimage =zero_batch

            optimizer.zero_grad()
            oimage = oimage.cuda()
            latents = vae.encode(oimage).latent_dist.sample().detach()

            msg = torch.randint(0, 2, (args.batch_size, args.bit_num)).cuda()
            _, wm_latent = sec_encoder(latents, msg.float())

            if warmup:
                watermarked_latents = gen_combined_latents(latents, wm_latent, scale=0.03)
            else:
                watermarked_latents = gen_combined_latents(latents, wm_latent)
            clean_image = decode_latents(latents).detach()
            watermarked_image = decode_latents(watermarked_latents)
            lpips_loss = loss_fn_alex(clean_image, watermarked_image).mean()
            prvl_loss = PRVL_loss(clean_image, watermarked_image)

            if epoch > 12:
                watermarked_image = noiser([watermarked_image,None],[0.4, 0.1, 0.2, 0.05, 0.1, 0.15])[0]
            else:
                watermarked_image = noiser([watermarked_image,None],[0.6, 0., 0.4, 0., 0., 0.])[0]

            reveal_output = sec_decoder(watermarked_image)

            # Create labels tensor
            labels = F.one_hot(msg, num_classes=2).float()
            # change to BCE loss
            msgloss = F.binary_cross_entropy_with_logits(reveal_output, labels.cuda())

            if len(msgloss_10buffer) == 10:
                msgloss_10buffer.pop(0)
            msgloss_10buffer.append(msgloss.item())

            # when the message loss is less than 0.1 for 10 consecutive batches, we consider the model is warmed up
            if len(msgloss_10buffer) == 10 and sum(msgloss_10buffer) / 10 < 0.1:
                warmup = False
                fixinit = False

            if warmup:
                loss = msgloss
            else:
                if epoch > 10:
                    loss = lpips_loss * 5 + msgloss * 1.0 + prvl_loss * 1.5
                elif epoch > 6:
                    loss = lpips_loss + msgloss
                else:
                    loss = msgloss

            loss.backward()
            optimizer.step()

            pbar.update(1)
            iterations += 1
            global_step = iterations
            print('lpips_loss: %.4f, msgloss: %.4f, prvl_loss: %.4f, loss: %.4f' % (lpips_loss, msgloss, prvl_loss, loss))
            writer.add_scalar('Loss/train', loss, iterations)
            writer.add_scalar('Loss/lpips_loss', lpips_loss, iterations)
            writer.add_scalar('Loss/prvl_loss', prvl_loss, iterations)
            writer.add_scalar('Loss/msgloss', msgloss, iterations)

            if global_step % 750 == 0 and batch_idx + 1 < steps_per_epoch:
                state = {
                    'identity_sha256': args.run_identity,
                    'sec_encoder': sec_encoder.state_dict(), 'sec_decoder': sec_decoder.state_dict(),
                    'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                    'rng_torch': torch.get_rng_state(), 'rng_cuda': torch.cuda.get_rng_state_all(),
                    'rng_python': random.getstate(), 'rng_numpy': np.random.get_state(),
                    'epoch': epoch, 'global_step': global_step, 'order': order,
                    'batch_offset': (batch_idx + 1) * args.batch_size, 'warmup': warmup,
                    'fixinit': fixinit, 'msgloss_10buffer': msgloss_10buffer,
                }
                latest = os.path.join(args.output_dir, 'checkpoints', 'latest_state.pth')
                temporary = latest + '.tmp'
                torch.save(state, temporary)
                os.replace(temporary, latest)

        watermarked_image_pil = torch_to_pil(watermarked_image)[0]
        watermarked_image_pil.save(f"{args.output_dir}/log_images/watermarked_{epoch}_{batch_idx}.png")

        sec_encoder.eval()
        sec_decoder.eval()
        with torch.no_grad():
            msg_val = torch.randint(0, 2, (args.batch_size, args.bit_num)).cuda()
            watermarked_latent, _ = sec_encoder(latents, msg_val.float())
            watermarked = decode_latents(watermarked_latent)
            decoded_msg = sec_decoder(watermarked)
            decoded_msg = torch.argmax(decoded_msg, dim=2)
            acc = 1 - torch.abs(decoded_msg - msg_val).sum().float() / (args.bit_num * args.batch_size)
            print(f"Epoch {epoch}: acc {acc}")
            writer.add_scalar('Accuracy/train', acc, epoch)

        print(f"Epoch {epoch}: loss {loss}, lpips_loss {lpips_loss}, msgloss {msgloss}, prvl_loss {prvl_loss}")

        scheduler.step()

        # Commit the next epoch boundary only after validation and scheduler
        # updates. A rerun resumes at this absolute epoch without restarting 40.
        boundary = {
            'identity_sha256': args.run_identity,
            'sec_encoder': sec_encoder.state_dict(), 'sec_decoder': sec_decoder.state_dict(),
            'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
            'rng_torch': torch.get_rng_state(), 'rng_cuda': torch.cuda.get_rng_state_all(),
            'rng_python': random.getstate(), 'rng_numpy': np.random.get_state(),
            'epoch': epoch + 1, 'global_step': global_step, 'order': None, 'batch_offset': 0,
            'warmup': warmup, 'fixinit': fixinit, 'msgloss_10buffer': [],
        }
        latest = os.path.join(args.output_dir, 'checkpoints', 'latest_state.pth')
        temporary = latest + '.tmp'
        torch.save(boundary, temporary)
        os.replace(temporary, latest)

        final_state = {
            'sec_decoder': sec_decoder.state_dict(),
            'sec_encoder': sec_encoder.state_dict(),
        }
        epoch_path = f"{args.output_dir}/checkpoints/state_dict_{epoch}.pth"
        temporary = epoch_path + '.tmp'
        torch.save(final_state, temporary)
        os.replace(temporary, epoch_path)

    writer.close()


if __name__ == "__main__":
    argparser = argparse.ArgumentParser()
    argparser.add_argument('--pretrained_model_name_or_path', type=str, default='runwayml/stable-diffusion-v1-5')
    argparser.add_argument('--epochs', type=int, default=40)
    argparser.add_argument('--batch_size', type=int, default=5)
    argparser.add_argument('--bit_num', type=int, default=48)
    argparser.add_argument('--resume_from_ckpt', type=str, default=None)
    argparser.add_argument('--dataset', type=str)
    argparser.add_argument('--output_dir', default='checkpoints')
    argparser.add_argument('--warmup', default=True)
    argparser.add_argument('--fixinit', default=True)
    argparser.add_argument('--random_aug', default=True)
    argparser.add_argument('--lr', type=float, default=0.001)
    argparser.add_argument('--seed', type=int, default=0)
    argparser.add_argument('--run_identity', type=str, default='untracked')
    args = argparser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.output_dir + '/logs', exist_ok=True)
    os.makedirs(f'{args.output_dir}/checkpoints', exist_ok=True)
    os.makedirs(f'{args.output_dir}/log_images', exist_ok=True)

    main(args)
