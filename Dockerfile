FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY videx/ videx/
COPY web/ web/

ENV VIDEX_DB=/data/videx.db \
    VIDEX_UPLOADS=/data/uploads \
    WHISPER_MODEL=base

RUN mkdir -p /data
VOLUME /data

EXPOSE 8765
CMD ["uvicorn", "videx.app:app", "--host", "0.0.0.0", "--port", "8765"]
