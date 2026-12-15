FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 DATA_DIR=/app/data
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
COPY examples ./examples
RUN pip install --no-cache-dir . && useradd --create-home appuser && mkdir -p /app/data && chown -R appuser:appuser /app/data
USER appuser
EXPOSE 8000
CMD ["uvicorn", "enterprisemind.api:app", "--host", "0.0.0.0", "--port", "8000"]

