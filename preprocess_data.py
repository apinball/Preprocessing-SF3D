import os
import cv2
import json
from tqdm import tqdm
import shutil

INPUT_DIR = "./clean_dataset"  # 아까 CLIP으로 걸러낸 깨끗한 이미지들
OUTPUT_DIR = "./final_training_data"  # 진짜 학습에 들어갈 최종 폴더


def prepare_final_dataset():
    # 1. 폴더 생성
    img_dir = os.path.join(OUTPUT_DIR, "images")
    cond_dir = os.path.join(OUTPUT_DIR, "conditioning_images")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(cond_dir, exist_ok=True)

    files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    if not files:
        print(f"'{INPUT_DIR}' 폴더가 비어있습니다. smart_filter를 먼저 확인하세요.")
        return

    print(f"학습용 데이터 쌍(Pair) 생성 시작... (총 {len(files)}개)")
    json_lines = []

    for filename in tqdm(files):
        try:
            src_path = os.path.join(INPUT_DIR, filename)

            # 2. 이미지 로드
            img = cv2.imread(src_path)
            if img is None: continue

            # 3. 윤곽선(Canny Edge) 추출 - 여기가 핵심!
            # 학습할 때 "이 선을 주면 -> 저 그림을 그려라" 하고 가르치기 위함
            edges = cv2.Canny(img, 100, 200)

            # 4. 저장 (원본과 윤곽선을 각각 저장)
            # 파일명 통일이 중요함
            cv2.imwrite(os.path.join(img_dir, filename), img)
            cv2.imwrite(os.path.join(cond_dir, filename), edges)

            # 5. 라벨링 (JSONL 작성)
            # 프롬프트는 일반적인 "3d asset"으로 통일해도,
            # ControlNet이 "윤곽선과 이미지의 관계"를 학습하므로 충분함.
            json_entry = {
                "text": "a high quality 3d render of a game asset, unreal engine 5 style, white background",
                "image": f"images/{filename}",
                "conditioning_image": f"conditioning_images/{filename}"
            }
            json_lines.append(json.dumps(json_entry))

        except Exception as e:
            print(f"처리 중 에러: {filename} - {e}")

    # 6. JSONL 파일 저장
    with open(os.path.join(OUTPUT_DIR, "train.jsonl"), 'w') as f:
        f.write('\n'.join(json_lines))

    print("\n모든 준비 완료!")
    print(f"최종 데이터셋 위치: {OUTPUT_DIR}")
    print(f"   ㄴ images/ (원본)")
    print(f"   ㄴ conditioning_images/ (스케치)")
    print(f"   ㄴ train.jsonl (설명서)")
    print("\n이제 'train.py'를 실행해서 학습을 시작하면 됩니다!")


if __name__ == "__main__":
    prepare_final_dataset()