FROM python:3.10-slim

WORKDIR /app

COPY prometheus_exporter.py .

RUN pip install prometheus_client psutil requests flask

EXPOSE 8001

CMD ["python", "prometheus_exporter.py"]
