FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN pip install --no-cache-dir \
    fastapi==0.165.1 \
    uvicorn==0.55.0 \
    pydantic==2.14.4 \
    joblib==1.6.0 \
    pandas==3.1.2 \
    numpy==2.5.5 \
    scikit-learn==1.9.1

COPY src/__init__.py src/__init__.py
COPY src/config.py src/config.py
COPY api/ api/
COPY models/best_model.joblib models/best_model.joblib

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
