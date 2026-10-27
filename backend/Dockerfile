# Build from repository root:
#   docker build -f backend/Dockerfile -t neurosight-backend .
FROM node:20-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip \
    && ln -sf python3 /usr/bin/python \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY backend/package*.json ./
RUN npm ci --omit=dev

COPY backend/ ./
COPY model /model

RUN pip install --no-cache-dir --break-system-packages -r requirements.txt

ENV MODEL_DIR=/model
ENV PORT=5000

EXPOSE 5000

CMD ["node", "server.js"]
