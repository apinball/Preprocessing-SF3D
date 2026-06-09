import os
import json
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from accelerate import Accelerator
from diffusers import (
    StableDiffusionControlNetPipeline,
    ControlNetModel,
    AutoencoderKL,
    UNet2DConditionModel,
    DDPMScheduler,
    UniPCMultistepScheduler
)
from transformers import CLIPTextModel, CLIPTokenizer
from diffusers.optimization import get_scheduler

# ==========================================
# ⚙️ 하이퍼파라미터 설정 (메모리 최적화)
# ==========================================
MODEL_NAME = "runwayml/stable-diffusion-v1-5"
CONTROLNET_MODEL = "lllyasviel/sd-controlnet-canny"  # 기존 Canny 모델에서 전이 학습(Transfer Learning)
DATA_DIR = "./final_training_data"
OUTPUT_DIR = "./my_custom_controlnet"

LEARNING_RATE = 1e-5
BATCH_SIZE = 1  # VRAM 절약을 위해 1로 설정
GRAD_ACCUMULATION = 4
NUM_EPOCHS = 5
IMAGE_SIZE = 512

class My3DAssetDataset(Dataset):
    def __init__(self, root_dir, tokenizer):
        self.root_dir = root_dir
        self.tokenizer = tokenizer

        # JSONL 읽기
        self.data = []
        with open(os.path.join(root_dir, "train.jsonl"), 'r') as f:
            for line in f:
                self.data.append(json.loads(line))

        # 이미지 전처리 (Normalize to [-1, 1])
        self.image_transforms = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])

        # 조건 이미지(Canny) 전처리 (Normalize to [0, 1])
        self.cond_transforms = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        # 이미지 로드
        img_path = os.path.join(self.root_dir, item["image"])
        cond_path = os.path.join(self.root_dir, item["conditioning_image"])

        image = Image.open(img_path).convert("RGB")
        cond_image = Image.open(cond_path).convert("RGB")  # Canny지만 RGB로 로드 (채널 맞춤)

        # 텍스트 토큰화
        text_input = self.tokenizer(
            item["text"],
            padding="max_length",
            truncation=True,
            max_length=77,
            return_tensors="pt"
        )

        return {
            "pixel_values": self.image_transforms(image),
            "conditioning_pixel_values": self.cond_transforms(cond_image),
            "input_ids": text_input.input_ids[0]
        }

def main():
    # Accelerator 설정
    accelerator = Accelerator(
        gradient_accumulation_steps=GRAD_ACCUMULATION,
        mixed_precision="fp16"
    )

    print(f"🚀 학습 시작! Device: {accelerator.device}")

    # 모델 로드
    tokenizer = CLIPTokenizer.from_pretrained(MODEL_NAME, subfolder="tokenizer")
    noise_scheduler = DDPMScheduler.from_pretrained(MODEL_NAME, subfolder="scheduler")
    text_encoder = CLIPTextModel.from_pretrained(MODEL_NAME, subfolder="text_encoder")
    vae = AutoencoderKL.from_pretrained(MODEL_NAME, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(MODEL_NAME, subfolder="unet")
    controlnet = ControlNetModel.from_pretrained(CONTROLNET_MODEL)

    # 학습되지 않을 모델 얼리기
    vae.requires_grad_(False)
    unet.requires_grad_(False)
    text_encoder.requires_grad_(False)

    # ControlNet 학습 모드 & Gradient Checkpointing (메모리 절약)
    controlnet.train()
    controlnet.enable_gradient_checkpointing()

    # 옵티마이저
    optimizer = torch.optim.AdamW(controlnet.parameters(), lr=LEARNING_RATE)

    # 데이터셋 & 로더
    dataset = My3DAssetDataset(DATA_DIR, tokenizer)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=1)

    # Accelerator 준비
    # (여기서 controlnet, optimizer, dataloader가 device로 이동됨)
    controlnet, optimizer, dataloader = accelerator.prepare(
        controlnet, optimizer, dataloader
    )

    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16

    vae.to(accelerator.device, dtype=weight_dtype)
    text_encoder.to(accelerator.device, dtype=weight_dtype)

    unet.to(accelerator.device, dtype=torch.float32)

    # ==========================================
    # 3. Training Loop
    # ==========================================
    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch + 1}/{NUM_EPOCHS} 시작")
        loss_total = 0.0

        for step, batch in enumerate(dataloader):
            with accelerator.accumulate(controlnet):
                # 1. Latent 변환
                # VAE가 fp16이므로 입력도 fp16으로 변환
                latents = vae.encode(batch["pixel_values"].to(dtype=weight_dtype)).latent_dist.sample()
                latents = latents * vae.config.scaling_factor

                # 2. 노이즈 추가
                # latents(fp16) -> noise(fp16) -> noisy_latents(fp16)
                noise = torch.randn_like(latents)
                timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (latents.shape[0],),
                                          device=latents.device)
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                # 3. 텍스트 임베딩 (fp16)
                encoder_hidden_states = text_encoder(batch["input_ids"])[0]

                # 4. ControlNet Forward
                # ControlNet은 accelerator가 관리하므로 자동 형변환됨
                # cond_image도 fp16으로 변환해서 넣어줌
                down_block_res_samples, mid_block_res_sample = controlnet(
                    noisy_latents,
                    timesteps,
                    encoder_hidden_states=encoder_hidden_states,
                    controlnet_cond=batch["conditioning_pixel_values"].to(dtype=weight_dtype),
                    return_dict=False,
                )

                # 5. UNet Forward
                model_pred = unet(
                    noisy_latents.float(),
                    timesteps,
                    encoder_hidden_states=encoder_hidden_states.float(),
                    down_block_additional_residuals=[sample.float() for sample in down_block_res_samples],
                    mid_block_additional_residual=mid_block_res_sample.float(),
                ).sample

                # 6. Loss 계산
                loss = F.mse_loss(model_pred.float(), noise.float(), reduction="mean")
                loss_total += loss.item()

                # 7. 역전파
                accelerator.backward(loss)
                optimizer.step()
                optimizer.zero_grad()

            if step % 10 == 0:
                print(f"   Step {step}/{len(dataloader)} - Loss: {loss.item():.4f}", end="\r")

        avg_loss = loss_total / len(dataloader)
        print(f"\nEpoch {epoch + 1} 완료 - 평균 Loss: {avg_loss:.4f}")

    print(f"\n모델 저장 중... ({OUTPUT_DIR})")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    unwrapped_controlnet = accelerator.unwrap_model(controlnet)
    unwrapped_controlnet.save_pretrained(OUTPUT_DIR)

    print("모든 학습 완료!")

if __name__ == "__main__":
    main()