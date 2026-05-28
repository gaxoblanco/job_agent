# docker/Dockerfile
# job_agent — imagen de la API

FROM python:3.11-slim

WORKDIR /app

# curl para healthchecks, ghostscript para pdfplumber
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ghostscript \
    && rm -rf /var/lib/apt/lists/*

# Dependencias — capa separada para cache
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Código fuente
COPY app/        ./app/
COPY conftest.py  ./
COPY pytest.ini   ./
COPY connectors/ ./connectors/
COPY scripts/    ./scripts/
COPY tests/      ./tests/

# data/ se monta como volumen — no se copia al build

EXPOSE 8080

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080", "--reload"]
