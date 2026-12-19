FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY common ./common
COPY shard_node ./shard_node
COPY api_gateway ./api_gateway
COPY seed ./seed
COPY demo ./demo

ENV PYTHONUNBUFFERED=1
