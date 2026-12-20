# --- сборка CUDA-расширения растеризатора для текстурирования (нужен nvcc) ---
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel AS build
ENV DEBIAN_FRONTEND=noninteractive TORCH_CUDA_ARCH_LIST="8.9" MAX_JOBS=4
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
RUN git clone https://github.com/Tencent/Hunyuan3D-2.git /src && cd /src && git checkout f8db63096c8282cb27354314d896feba5ba6ff8a
RUN cd /src/hy3dgen/texgen/custom_rasterizer && pip wheel --no-build-isolation --no-deps -w /wheels . \
    && cd /src/hy3dgen/texgen/differentiable_renderer && pip install pybind11 \
    && c++ -O3 -Wall -shared -std=c++11 -fPIC $(python -m pybind11 --includes) mesh_processor.cpp \
       -o /wheels/mesh_processor$(python3-config --extension-suffix)

FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 \
    U2NET_HOME=/opt/u2net HF_HOME=/models/hf HY3DGEN_MODELS=/models/hy3dgen DATA_DIR=/data

RUN apt-get update && apt-get install -y --no-install-recommends git libgl1 libopengl0 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# фиксируем версии для всех pip install ниже
COPY constraints.txt /opt/constraints.txt
ENV PIP_CONSTRAINT=/opt/constraints.txt

# Hunyuan3D-2: форма + текстура (Hunyuan3D-Paint)
RUN pip install "git+https://github.com/Tencent/Hunyuan3D-2.git@f8db63096c8282cb27354314d896feba5ba6ff8a"

RUN pip install fastapi "uvicorn[standard]" python-multipart "rembg==2.0.*" onnxruntime \
        "mediapipe==0.10.21" manifold3d scipy scikit-image pillow-heif "numpy<2" \
        xatlas pygltflib

# растеризатор и C++-инпейнт текстуры из этапа сборки
COPY --from=build /wheels /wheels
RUN pip install /wheels/*.whl \
    && cp /wheels/mesh_processor*.so $(python -c "import hy3dgen,os;print(os.path.dirname(hy3dgen.__file__))")/texgen/differentiable_renderer/

# модель вырезания фона — внутрь образа
RUN python -c "from rembg import new_session; new_session('isnet-general-use')"

WORKDIR /app
COPY app /app
EXPOSE 8000
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
