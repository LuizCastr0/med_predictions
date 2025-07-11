FROM python:3.10-slim
WORKDIR /app
COPY app.py modelo_randomforest.pkl ./
RUN pip install flask scikit-learn joblib numpy
EXPOSE 5000
CMD ["python", "app.py"]
