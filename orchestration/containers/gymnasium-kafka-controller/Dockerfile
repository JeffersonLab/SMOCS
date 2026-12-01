FROM python:3.10-slim

WORKDIR /app

# Copy requirements and install Python dependencies
COPY orchestration/containers/gymnasium-kafka-controller/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the entire smocs package (from root build context)
COPY smocs ./smocs
# config.yaml is not baked in: docker-compose bind-mounts orchestration/config.yaml at /app/config.yaml,
# so config edits only need a container restart, not a rebuild.

# Set Python path
ENV PYTHONPATH=/app