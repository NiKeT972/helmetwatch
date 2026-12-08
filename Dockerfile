FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860 \
    HELMETWATCH_PUBLIC_DEMO=1 \
    MALLOC_ARENA_MAX=2 \
    OUTPUT_DIR=/tmp/helmetwatch \
    DB_PATH=/tmp/helmetwatch/demo.sqlite

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 1000 appuser
WORKDIR /app
COPY requirements.txt .
RUN grep -E '^(torch|torchvision)==' requirements.txt > /tmp/torch-requirements.txt \
    && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu -r /tmp/torch-requirements.txt \
    && pip install --no-cache-dir -r requirements.txt \
    && rm /tmp/torch-requirements.txt
COPY app.py .
COPY helmetwatch/ helmetwatch/
COPY configs/ configs/
COPY samples/ samples/
USER appuser
EXPOSE 7860
CMD ["python", "app.py"]
