import torch
import sys
import os
import types
import numpy as np
import cv2
import rembg
from PIL import Image, ImageDraw, ImageFont
import gc

def safe_custom_fwd(*args, **kwargs):
    kwargs.pop('device_type', None)
    return torch.cuda.amp.custom_fwd(*args, **kwargs)


def safe_custom_bwd(*args, **kwargs):
    kwargs.pop('device_type', None)
    return torch.cuda.amp.custom_bwd(*args, **kwargs)


if not hasattr(torch, 'amp'):
    torch.amp = types.ModuleType('torch.amp')

setattr(torch.amp, 'custom_bwd', safe_custom_bwd)
setattr(torch.amp, 'custom_fwd', safe_custom_fwd)

print("PyTorch 호환성 패치 적용 완료")

from sf3d.system import SF3D  # <--- 위치 이동됨 (핵심)
from diffusers import StableDiffusionControlNetImg2ImgPipeline, ControlNetModel, UniPCMultistepScheduler

INPUT_DIR = "/app/stable-fast-3d/data"
OUTPUT_DIR = "/app/stable-fast-3d/data/comparison_result"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 모델 경로
CUSTOM_MODEL_PATH = "./my_custom_controlnet"  # 내가 학습시킨 모델
STANDARD_MODEL_ID = "lllyasviel/sd-controlnet-canny"  # 비교군 (기존 모델)

os.makedirs(OUTPUT_DIR, exist_ok=True)

def has_local_controlnet(path):
    if not os.path.isdir(path):
        return False

    has_config = os.path.exists(os.path.join(path, "config.json"))
    has_weights = any(
        os.path.exists(os.path.join(path, filename))
        for filename in (
            "diffusion_pytorch_model.safetensors",
            "diffusion_pytorch_model.bin",
            "model.safetensors",
        )
    )
    return has_config and has_weights

def get_canny_image(image):
    """Canny Edge 추출"""
    image = np.array(image)
    edges = cv2.Canny(image, 100, 200)
    edges = edges[:, :, None]
    edges = np.concatenate([edges, edges, edges], axis=2)
    return Image.fromarray(edges)


def run_sd_with_controlnet(image, model_path, prompt, name):
    print(f"[{name}] 스타일 변환 생성 중...")

    if name == "Custom" and not has_local_controlnet(model_path):
        print(f"경고: 커스텀 모델 경로({model_path})가 없습니다. 스킵합니다.")
        return None

    try:
        controlnet = ControlNetModel.from_pretrained(model_path, torch_dtype=torch.float16)

        pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
            "runwayml/stable-diffusion-v1-5",
            controlnet=controlnet,
            torch_dtype=torch.float16,
            safety_checker=None,
            requires_safety_checker=False
        ).to(DEVICE)

        pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)

        # Canny 추출
        control_image = get_canny_image(image)

        # 이미지 전처리 (512x512 리사이즈)
        input_image = image.convert("RGB").resize((512, 512))
        control_image = control_image.resize((512, 512))

        # 생성
        with torch.no_grad():
            result = pipe(
                prompt=prompt,
                negative_prompt="blur, low quality, distortion, flat, 2d, sketch, watermark, text, bad anatomy, messy background",
                image=input_image,
                control_image=control_image,
                strength=0.6,
                guidance_scale=7.5,
                controlnet_conditioning_scale=0.7,
                num_inference_steps=30
            ).images[0]

        # 메모리 정리
        del pipe, controlnet
        torch.cuda.empty_cache()
        gc.collect()

        return result

    except Exception as e:
        print(f"{name} 실패: {e}")
        return None


def create_grid_image(images, labels, save_path):
    valid_images = []
    valid_labels = []

    for img, lbl in zip(images, labels):
        if img is not None:
            valid_images.append(img)
            valid_labels.append(lbl)

    if not valid_images: return

    w, h = valid_images[0].size
    grid = Image.new('RGB', (w * len(valid_images), h + 50), (255, 255, 255))
    draw = ImageDraw.Draw(grid)

    for i, img in enumerate(valid_images):
        grid.paste(img, (i * w, 50))
        draw.text((i * w + 10, 10), valid_labels[i], fill="black")

    grid.save(save_path)
    print(f"2D 비교 이미지 저장됨: {save_path}")

def main():
    if not os.path.exists(INPUT_DIR):
        print(f"입력 폴더 없음: {INPUT_DIR}")
        return

    files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    if not files:
        print("이미지가 없습니다.")
        return

    target = files[0]
    print(f"비교 실험 시작: {target}")

    orig_path = os.path.join(INPUT_DIR, target)
    orig = Image.open(orig_path).convert("RGB")

    print("✂전처리: 배경 제거 중...")
    session = rembg.new_session()
    no_bg = rembg.remove(orig, session=session)

    input_img = Image.new("RGB", no_bg.size, (255, 255, 255))
    input_img.paste(no_bg, mask=no_bg.split()[3])
    input_img = input_img.resize((512, 512))

    # 공통 프롬프트
    PROMPT = "(blue mana potion:1.5), blue liquid, glowing sapphire elixir, magical blue light, high quality 3d render"

    # 2. 모델 실행 (Standard vs Custom)
    img_standard = run_sd_with_controlnet(input_img, STANDARD_MODEL_ID, PROMPT, "Standard")
    img_custom = run_sd_with_controlnet(input_img, CUSTOM_MODEL_PATH, PROMPT, "Custom")

    # 3. 2D 비교 결과 저장
    create_grid_image(
        [input_img, img_standard, img_custom],
        ["Input", "Standard ControlNet", "My Custom ControlNet"],
        os.path.join(OUTPUT_DIR, "comparison_2d_view.png")
    )

    # 4. SF3D 실행 (3D 변환)
    print("SF3D 모델 로딩 및 3D 변환 시작...")
    try:
        # 메모리 확보
        torch.cuda.empty_cache()

        sf3d = SF3D.from_pretrained(
            "stabilityai/stable-fast-3d",
            config_name="config.yaml",
            weight_name="model.safetensors"
        )
        sf3d.to(DEVICE).eval()

        for name, img in [("standard", img_standard), ("custom", img_custom)]:
            if img is None: continue

            print(f"3D 변환 중: {name}")

            # SF3D 입력용 배경 제거 (투명 배경)
            inp = rembg.remove(img, session=session)

            with torch.no_grad():
                res = sf3d.run_image(inp, bake_resolution=1024)
                # 결과 처리 (리스트/튜플 대응)
                if isinstance(res, (list, tuple)):
                    mesh = res[0]
                else:
                    mesh = res

                save_path = os.path.join(OUTPUT_DIR, f"{target}_{name}.glb")
                mesh.export(save_path)
                print(f"저장됨: {save_path}")

    except Exception as e:
        print(f"SF3D 에러: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
