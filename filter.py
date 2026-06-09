import os
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
import shutil

# ==========================================
# 설정
# ==========================================
INPUT_DIR = "./rendered_dataset"  # 원본 이미지 폴더
OUTPUT_DIR = "./clean_dataset"  # 합격한 이미지만 모을 폴더
TRASH_DIR = "./trash_dataset"  # 불량품 격리 폴더 (확인용)
CONFIDENCE_THRESHOLD = 0.8  # 80% 이상 확신할 때만 합격

# AI가 판단할 기준 (텍스트 프롬프트)
# [0]: 불량품에 대한 묘사
# [1]: 정상 제품에 대한 묘사
LABELS = [
    "a blank white image, empty background, pure noise, black screen, glitch",  # 불량
    "a high quality 3d render of an object, game asset, isometric view, character, vehicle"  # 정상
]


def run_smart_filter():
    print("AI(CLIP) 스마트 데이터 정제 시작...")

    # 1. 모델 로드 (가벼운 ViT-Base 모델 사용)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(TRASH_DIR, exist_ok=True)

    files = [f for f in os.listdir(INPUT_DIR) if f.endswith('.png')]
    total = len(files)
    passed = 0

    print(f"📂 총 {total}장 분석 시작...\n")

    for idx, filename in enumerate(files):
        try:
            path = os.path.join(INPUT_DIR, filename)
            image = Image.open(path).convert("RGB")

            inputs = processor(
                text=LABELS,
                images=image,
                return_tensors="pt",
                padding=True
            ).to(device)

            with torch.no_grad():
                outputs = model(**inputs)

            # 확률 계산 (Softmax)
            probs = outputs.logits_per_image.softmax(dim=1)  # [[불량확률, 정상확률]]
            bad_score = probs[0][0].item()
            good_score = probs[0][1].item()

            # 3. 판단 및 분류
            if good_score > bad_score and good_score > CONFIDENCE_THRESHOLD:
                # 합격: Clean 폴더로 복사
                shutil.copy(path, os.path.join(OUTPUT_DIR, filename))
                print(f"[{idx + 1}/{total}] ✅ 합격 ({good_score:.2f}): {filename}")
                passed += 1
            else:
                # 불합격: Trash 폴더로 이동 (혹시 모르니 삭제 대신 이동)
                shutil.copy(path, os.path.join(TRASH_DIR, filename))
                print(f"[{idx + 1}/{total}] 🗑️ 탈락 ({bad_score:.2f} - 불량판정): {filename}")

        except Exception as e:
            print(f"에러 발생 {filename}: {e}")

    print("\n========================================")
    print(f"정제 완료!")
    print(f"   - 총 파일: {total}")
    print(f"   - 살아남음: {passed} (저장소: {OUTPUT_DIR})")
    print(f"   - 버려짐: {total - passed} (저장소: {TRASH_DIR})")
    print("========================================")


if __name__ == "__main__":
    run_smart_filter()