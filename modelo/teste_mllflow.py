import mlflow

mlflow.set_tracking_uri("http://localhost:5001")
mlflow.set_experiment("teste_rapido")

with mlflow.start_run():
    mlflow.log_param("teste_param", 123)
    mlflow.log_metric("teste_metric", 0.456)

print("Log feito com sucesso!")
