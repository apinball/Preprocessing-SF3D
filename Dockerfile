FROM pytorch/pytorch:2.1.2-cuda11.8-cudnn8-devel

# 환경 설정
ENV DEBIAN_FRONTEND=noninteractive
ENV FORCE_CUDA="1"
ENV TORCH_CUDA_ARCH_LIST="6.0 6.1 7.0 7.5 8.0 8.6+PTX"
ENV CUDA_HOME="/usr/local/cuda"

# 1. 시스템 패키지 설치 (헤더 파일 포함)
RUN apt-get update && apt-get install -y \
    git \
    build-essential \
    ninja-build \
    libgl1-mesa-glx \
    libgl1-mesa-dev \
    libglu1-mesa-dev \
    libegl1-mesa-dev \
    libgles2-mesa-dev \
    tzdata \
    && rm -rf /var/lib/apt/lists/*

# 2. 작업 폴더 설정
WORKDIR /app

# 3. SF3D 코드 다운로드
RUN git clone https://github.com/stability-AI/stable-fast-3d.git

# 4. 파이썬 라이브러리 설치
WORKDIR /app/stable-fast-3d
RUN pip install --upgrade pip setuptools wheel
RUN pip install -r requirements.txt
RUN pip install diffusers==0.24.0 accelerate opencv-python-headless objaverse torchvision

# 5. 실행 스크립트 복사 및 데이터 폴더 생성
COPY run.py /app/stable-fast-3d/run.py
RUN mkdir -p /app/stable-fast-3d/data

# 6. [중요] 실행 명령어를 'bash'로 변경하여 컨테이너가 바로 꺼지지 않게 함
CMD ["bash"]
