# Small image on purpose. On a platform that scales to zero, image size is part
# of cold-start time, and cold-start time is part of the bill.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_DIR=/app/model \
    LABEL_COL=type

WORKDIR /app

# Dependencies first, so a code change does not reinstall scikit-learn.
COPY deploy/service/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY deploy/service/main.py .

# The trained model is NOT in the repository: it is derived from CC BY-NC data,
# so shipping it inside an MIT repo would misstate its licence. Build it first
# with `python src/train_classifier.py --label type`, which takes four seconds,
# and it gets baked into this private image here.
COPY model/ model/

# Cloud Run sets PORT. Default to 8080 for local runs.
ENV PORT=8080
EXPOSE 8080

# One worker: the model is already vectorised and the container is sized for a
# single vCPU, so extra workers would just multiply the memory by the model size
# for no throughput. Measure before changing this.
CMD exec uvicorn main:app --host 0.0.0.0 --port ${PORT} --workers 1
