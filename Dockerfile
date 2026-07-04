# Python 3.11 (markitdown needs >= 3.10). "slim" = a small Debian-based image.
FROM python:3.11-slim

# Don't write .pyc files; send logs straight to the console (no buffering).
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install dependencies FIRST and on their own layer. Docker caches this layer, so it
# only re-runs pip when requirements.txt changes (not on every code edit).
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the application code and the seed knowledge base into the image.
COPY app/ ./app/
COPY static/ ./static/
COPY docs/ ./docs/

# Folders used at runtime for imports and generated indexes (also used as volume mounts).
RUN mkdir -p /app/raw /app/.kb

# uvicorn serves the FastAPI app on port 8000.
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
