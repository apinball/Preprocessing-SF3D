import torch
import sys
import os
import types
import numpy as np
import cv2  # OpenCV 추가 (Canny 추출용)
import rembg
from PIL import Image
from sf3d.system import SF3D
from diffusers import StableDiffusionControlNetImg2ImgPipeline, ControlNetModel, UniPCMultistepScheduler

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

# 2. 설정 및 경로
INPUT_DIR = "/app/stable-fast-3d/data"
OUTPUT_DIR = "/app/stable-fast-3d/data/output"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MY_TRAINED_MODEL_PATH = "./my_custom_controlnet"


# 3. 헬퍼 함수: Canny Edge(윤곽선) 생성 및 스타일 변환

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

# ★ [수정됨] Depth 대신 Canny Edge를 추출하는 함수로 교체
def get_canny_image(image):

    print("윤곽선(Canny) 추출 중...")
    image = np.array(image)
    # 임계값(100, 200)은 학습 데이터 만들 때 썼던 값과 동일하게 맞춤
    edges = cv2.Canny(image, 100, 200)

    edges = edges[:, :, None]
    edges = np.concatenate([edges, edges, edges], axis=2)

    return Image.fromarray(edges)

def apply_style_with_controlnet(image, prompt, strength=0.5):

    print(f"커스텀 모델로 스타일 변환 중... 프롬프트: {prompt}")

    # 1. Canny 이미지 준비 (학습 때와 동일한 조건)
    control_image = get_canny_image(image)

    if has_local_controlnet(MY_TRAINED_MODEL_PATH):
        controlnet_path = MY_TRAINED_MODEL_PATH
        print(f"학습된 모델 로드: {MY_TRAINED_MODEL_PATH}")
    else:
        print("학습된 모델을 찾을 수 없어 기본 Canny 모델을 사용합니다.")
        controlnet_path = "lllyasviel/sd-controlnet-canny"

    controlnet = ControlNetModel.from_pretrained(
        controlnet_path,
        torch_dtype=torch.float16
    )

    # 3. Stable Diffusion 파이프라인 로드
    pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        controlnet=controlnet,
        torch_dtype=torch.float16,
        safety_checker=None,
        requires_safety_checker=False
    )

    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.to(DEVICE)

    input_image = image.convert("RGB").resize((512, 512))
    control_image = control_image.resize((512, 512))

    # 4. 생성 실행
    with torch.no_grad():
        styled_image = pipe(
            prompt=prompt,
            negative_prompt="blur, low quality, distortion, messy, flat, 2d, sketch, watermark, text, bad anatomy",
            image=input_image,  # 원본 (색감 참조용)
            control_image=control_image,  # 윤곽선 (형태 가이드용)
            strength=strength,  # 변환 강도 (0.4 ~ 0.7)
            guidance_scale=7.5,
            controlnet_conditioning_scale=1.0,
            num_inference_steps=30
        ).images[0]

    del pipe, controlnet
    torch.cuda.empty_cache()

    return styled_image

# 4. 메인 실행 코드
def run_pipeline():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if not os.path.exists(INPUT_DIR):
        print(f"폴더 없음: {INPUT_DIR}")
        return

    files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    if not files:
        print("이미지 없음")
        return

    target_image = files[0]
    input_path = os.path.join(INPUT_DIR, target_image)
    print(f"처리 시작: {target_image}")

    # 1. 원본 로드
    original_img = Image.open(input_path).convert("RGB")

    # 2. 1차 배경 제거
    print("1차 배경 제거...")
    session = rembg.new_session()
    img_no_bg = rembg.remove(original_img, session=session)

    white_bg_img = Image.new("RGB", img_no_bg.size, (255, 255, 255))
    white_bg_img.paste(img_no_bg, mask=img_no_bg.split()[3])

    # 3. 스타일 프롬프트 (학습시켰던 데이터의 느낌을 텍스트로도 보조)
    STYLE_PROMPT = "high quality 3d render, game asset style, blender render, clean geometry, studio lighting, isometric view, white background"

    # 4. 커스텀 스타일 변환 실행
    try:
        styled_img = apply_style_with_controlnet(white_bg_img, STYLE_PROMPT, strength=0.6)

        # 중간 결과 확인
        styled_img.save(os.path.join(OUTPUT_DIR, "debug_custom_style.png"))

        # 5. 2차 배경 제거
        print("2차 배경 제거...")
        final_input_img = rembg.remove(styled_img, session=session)

    except Exception as e:
        print(f"스타일 변환 실패: {e}")
        import traceback
        traceback.print_exc()
        return

    # 6. SF3D 실행
    print("SF3D 모델 로딩 및 생성...")
    try:
        torch.cuda.empty_cache()

        model = SF3D.from_pretrained(
            "stabilityai/stable-fast-3d",
            config_name="config.yaml",
            weight_name="model.safetensors",
        )
        model.to(DEVICE)
        model.eval()

        with torch.no_grad():
            results = model.run_image(final_input_img, bake_resolution=1024)
            if isinstance(results, (list, tuple)):
                mesh = results[0]
            else:
                mesh = results

            save_name = os.path.splitext(target_image)[0] + "_custom.glb"
            save_path = os.path.join(OUTPUT_DIR, save_name)
            mesh.export(save_path)

        print(f"최종 완료! 저장 위치: {save_path}")

    except Exception as e:
        print(f"SF3D 생성 실패: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    run_pipeline()
