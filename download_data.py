import objaverse
import os
import shutil
import gc
import multiprocessing
import time
import random

DOWNLOAD_DIR = "./raw_models"
TARGET_COUNT = 160
BATCH_SIZE = 5  # 한번에 5개씩만 처리
TIMEOUT_SECONDS = 45  # 45초 지나면 칼같이 자름
MAX_SIZE_MB = 50

def worker_download(uids, download_dir, max_size_mb):
    try:

        objects = objaverse.load_objects(uids=uids, download_processes=1)

        saved = 0
        skipped = 0

        for uid, path in objects.items():
            if not os.path.exists(path): continue

            # 용량 체크
            try:
                size_mb = os.path.getsize(path) / (1024 * 1024)
                if size_mb > max_size_mb:
                    os.remove(path)  # 삭제
                    skipped += 1
                    continue

                # 파일 이동
                if path.endswith(".glb") or path.endswith(".gltf"):
                    ext = os.path.splitext(path)[1]
                    new_path = os.path.join(download_dir, f"{uid}{ext}")
                    shutil.move(path, new_path)
                    saved += 1
            except:
                pass

        return saved
    except Exception:
        return 0


def download_models():
    os.makedirs(DOWNLOAD_DIR, exist_ok=True)

    print("UID 목록 로드 중...")
    try:
        all_uids = objaverse.load_uids()
        # 랜덤하게 섞어서 다양한 모델 확보
        random.shuffle(all_uids)
    except Exception as e:
        print(f"UID 로드 실패: {e}")
        return

    # 이미 받은 파일 확인
    existing_files = set(f.split('.')[0] for f in os.listdir(DOWNLOAD_DIR))
    target_uids = [uid for uid in all_uids if uid not in existing_files][:TARGET_COUNT]

    total_uids = len(target_uids)
    print(f"다운로드 목표: {total_uids}개")

    success_total = 0

    # 배치 루프
    for i in range(0, total_uids, BATCH_SIZE):
        batch_uids = target_uids[i: i + BATCH_SIZE]
        current_batch_num = (i // BATCH_SIZE) + 1

        print(f"Processing Batch {current_batch_num}...", end="\r")

        p = multiprocessing.Process(
            target=worker_download,
            args=(batch_uids, DOWNLOAD_DIR, MAX_SIZE_MB)
        )
        p.start()
        p.join(timeout=TIMEOUT_SECONDS)

        if p.is_alive():
            print(f"\n시간 초과! 프로세스 강제 종료")
            p.terminate()
            p.join()  # 좀비 프로세스 방지

        # 가비지 컬렉션 (메모리 청소)
        gc.collect()

    print(f"\n\n다운로드 작업 종료! 확인해보세요: {DOWNLOAD_DIR}")


if __name__ == "__main__":
    download_models()