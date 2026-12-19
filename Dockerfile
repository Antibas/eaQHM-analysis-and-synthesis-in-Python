# Use a specific version of Python on Alpine
FROM python:3.10-alpine

# Set the working directory (created automatically)
WORKDIR /app

RUN apk add --no-cache tzdata

# Install dependencies first so this layer is cached when only code changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the project (see .dockerignore for what is left out)
COPY . .

EXPOSE 8000

# Bind to all interfaces so the published port is reachable from the host,
# and run without auto-reload. The port comes from API_PORT at runtime.
CMD ["sh", "-c", "exec uvicorn main:app --host 0.0.0.0 --port ${API_PORT:-8000}"]
