
from mlflow.tracking import MlflowClient

client = MlflowClient()

run_ids = [
    "6b12d69afbae4f8f877c13419a5c513b",
    "33676e6c83e54c54a5c83058462b6e52",
]

for run_id in run_ids:

    print("\nRUN:", run_id)

    for metric in ["train_loss", "validation_loss"]:

        history = client.get_metric_history(run_id, metric)

        first = history[0].value if history else None
        last = history[-1].value if history else None

        print(
            metric,
            "points:", len(history),
            "first:", first,
            "last:", last,
        )
