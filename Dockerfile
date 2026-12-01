FROM python:3.11-slim

WORKDIR /app

# Required by opencv-python-headless and mediapipe on Debian slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Non-root user for Hugging Face Spaces compatibility
RUN useradd -m -u 1000 user
COPY --chown=user:user backend ./backend
COPY --chown=user:user frontend ./frontend

USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    TF_CPP_MIN_LOG_LEVEL=2

EXPOSE 7860
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "7860"]
