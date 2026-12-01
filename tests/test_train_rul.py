from mlflow.tracking import MlflowClient

from predictive_maintenance.models.train_rul import log_tracking_check


def test_tracking_check_persists_finished_run(tmp_path, monkeypatch):
    uri = f"sqlite:///{(tmp_path / 'tracking.db').as_posix()}"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    run_id = log_tracking_check()
    client = MlflowClient(tracking_uri=uri)
    run = client.get_run(run_id)
    assert run.info.status == "FINISHED"
    assert run.data.params["test"] == "1"
    assert run.data.metrics["dummy"] == 0.5
    assert client.get_experiment(run.info.experiment_id).name == "rul-tracking-checks"
