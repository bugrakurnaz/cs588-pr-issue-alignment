FROM cs588-mbart-pilot:20261116
USER root
ENV USE_TORCH=1 USE_TF=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
RUN python -m pip install --no-cache-dir torch==2.2.2+cpu --index-url https://download.pytorch.org/whl/cpu
RUN python -m pip install --no-cache-dir huggingface-hub==0.23.5 safetensors==0.4.5 accelerate==0.30.1 pytest-xdist==3.6.1 parameterized==0.9.0 psutil==6.1.1 timeout-decorator==0.5.0 pillow==10.4.0 scipy==1.10.1 attrs==24.2.0 datasets==2.19.2 pyarrow==16.1.0 pandas==2.0.3
USER agent
WORKDIR /workspace
