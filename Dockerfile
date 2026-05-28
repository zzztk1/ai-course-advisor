FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --upgrade pip \
    && pip install -r requirements.txt

COPY src ./src
COPY prompts ./prompts
COPY knowledge_base ./knowledge_base
COPY .env.example ./.env.example

RUN mkdir -p /app/chroma_db

EXPOSE 8000

CMD ["python", "src/main.py"]
