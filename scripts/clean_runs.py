"""Garde, par nom de run, le dernier run FINISHED ; supprime les doublons et les runs en échec."""
import sys

import mlflow

DRY_RUN = "--apply" not in sys.argv
mlflow.set_tracking_uri("sqlite:///mlflow.db")
client = mlflow.MlflowClient()

for exp in client.search_experiments():
    runs = client.search_runs([exp.experiment_id], order_by=["attributes.start_time DESC"], max_results=5000)
    seen = set()
    for run in runs:
        if run.data.tags.get("mlflow.parentRunId"):  # essais Optuna imbriqués : on n'y touche pas
            continue
        name = run.info.run_name
        if run.info.status == "FINISHED" and name not in seen:
            seen.add(name)
            continue
        print(f"{'[simulation] ' if DRY_RUN else ''}suppression : {exp.name} / {name} ({run.info.status}) {run.info.run_id[:8]}")
        if not DRY_RUN:
            client.delete_run(run.info.run_id)