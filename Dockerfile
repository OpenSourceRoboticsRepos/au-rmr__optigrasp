# OptiGrasp (au-rmr/optigrasp): replication image. Weights are inside, the demo needs no network.
#   docker build -t osrr/au-rmr__optigrasp:demo .
#   docker run --rm --init --network none osrr/au-rmr__optigrasp:demo                 # CPU
#   docker run --rm --init --network none --gpus all osrr/au-rmr__optigrasp:demo      # GPU
# Keep the figure and the table: add  -v "$PWD/out:/out" -e OUT_DIR=/out --user "$(id -u)"
# Upstream tests (GPU): ... --gpus all osrr/au-rmr__optigrasp:demo python -m pytest -v -p no:cacheprovider tests
# torch cu121 also runs on older cards (checked on a Pascal Quadro P3000).
FROM python:3.10-slim-bookworm
# One resolve over both indexes: the PyTorch index alone offers some dependencies only as source archives.
RUN pip install --no-cache-dir --only-binary :all: --extra-index-url https://download.pytorch.org/whl/cu121 \
    torch==2.5.1+cu121 torchvision==0.20.1+cu121 numpy==1.26.4 \
    opencv-python-headless==4.10.0.84 matplotlib==3.9.2 pytest==8.3.3
ADD --chmod=644 --checksum=sha256:0da4738de666148a893f0c08d0f3aaeaf5fbe2a81d4e450d8985d688379360b3 \
    https://github.com/au-rmr/optigrasp/releases/download/v0.1.0/hardware_comms_30_c.state_dict.pth /opt/hardware_comms_30_c.state_dict.pth
WORKDIR /opt/optigrasp
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir --no-deps .
COPY tests ./tests
COPY docker ./docker
ENV OPTIGRASP_WEIGHTS=/opt/hardware_comms_30_c.state_dict.pth MPLCONFIGDIR=/tmp/mpl PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN useradd -m demo
USER demo
CMD ["python", "docker/demo.py"]
