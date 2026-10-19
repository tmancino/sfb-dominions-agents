"""Local, append-only experiment evidence; remote tracking is explicitly optional."""

import hashlib
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path


class Journal:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, event, **fields):
        with self.path.open("a") as stream:
            stream.write(
                json.dumps({"event": event, "time": time.time(), **fields}, allow_nan=False) + "\n"
            )
            stream.flush()
            os.fsync(stream.fileno())

    def log_metrics(self, metrics, step=0):
        self.record("metrics", metrics=metrics, step=step)

    def log_artifact(self, path):
        artifact = Path(path)
        self.record(
            "artifact",
            path=str(artifact.resolve()),
            sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
        )


@contextmanager
def start_run(work, *, tracking="local", **metadata):
    journal = Journal(Path(work) / "run-events.jsonl")
    journal.record("start", tracking=tracking, **metadata)
    try:
        if tracking == "local":
            yield journal
        elif tracking == "mlflow":
            from scripts import te_mlflow

            with te_mlflow.start_run(**metadata) as remote:

                class Mirrored:
                    def log_metrics(self, metrics, step=0):
                        journal.log_metrics(metrics, step)
                        remote.log_metrics(metrics, step=step)

                    def log_artifact(self, path):
                        journal.log_artifact(path)
                        remote.log_artifact(path)

                yield Mirrored()
        else:
            raise ValueError(f"Unknown tracking mode: {tracking}")
    except BaseException as exc:
        journal.record("end", status="failed", error_type=type(exc).__name__)
        raise
    else:
        journal.record("end", status="finished")
