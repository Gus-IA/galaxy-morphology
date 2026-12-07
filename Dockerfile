FROM python:3.11-slim

WORKDIR /app

# CPU-only PyTorch; matching torch and torchvision versions from the same index
RUN pip install --no-cache-dir torch==2.2.0 torchvision==0.17.0 \
    --index-url https://download.pytorch.org/whl/cpu

COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

COPY predict.py .
COPY models/final.pt models/final.pt

EXPOSE 9696
CMD ["uvicorn", "predict:app", "--host", "0.0.0.0", "--port", "9696"]