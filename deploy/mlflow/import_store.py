"""Copies a folder of MLflow runs, such as ``./mlruns``, into the server's database.

MLflow's own tool copies the records but not the files, whose addresses still point to folders
of the machine that made them. Here the files are copied as well, and get addresses that the
server answers for. The source is only read.

Usage: ``python import_store.py SOURCE TARGET``. It does nothing if the target has a database.
"""

import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

DATABASE = "mlflow.db"
#: Every column with the address of a file or folder
COLUMNS = (
    ("experiments", "artifact_location"),
    ("runs", "artifact_uri"),
    ("logged_models", "artifact_location"),
    ("model_versions", "source"),
    ("model_versions", "storage_location"),
)


def import_store(source: Path, target: Path) -> bool:
    """Whether there was something to import."""
    database = target / DATABASE
    if database.exists():
        print(f"{database} exists, so nothing is imported.", flush=True)
        return False
    if not any(source.glob("*/meta.yaml")):
        print(f"{source} has no runs to import.", flush=True)
        return False
    target.mkdir(parents=True, exist_ok=True)
    unfinished = target / f".{DATABASE}"
    for file in target.glob(f".{DATABASE}*"):  # of an import that was interrupted
        file.unlink()
    # In its own process, because it does not close its connections to the database.
    command = ["-m", "mlflow", "migrate-filestore", "--no-progress", "--source", str(source)]
    target_uri = f"sqlite:///{unfinished.resolve()}"
    subprocess.run([sys.executable, *command, "--target", target_uri], check=True)

    for folder in source.glob("*/*/artifacts"):
        place = folder.relative_to(source)
        shutil.copytree(folder, target / "artifacts" / place, dirs_exist_ok=True)
    rewrite_addresses(unfinished)
    unfinished.rename(database)  # only a complete import counts
    print(f"Imported {source} into {database}.", flush=True)
    return True


def rewrite_addresses(database: Path) -> None:
    """``file:///…/mlruns/<experiment>/…`` becomes ``mlflow-artifacts:/<experiment>/…``."""
    connection = sqlite3.connect(database)
    with connection:
        roots = {
            location.removesuffix(f"/{number}")
            for number, location in connection.execute(
                "SELECT experiment_id, artifact_location FROM experiments"
            )
            if location
        }
        for table, column in COLUMNS:
            for root in roots:
                connection.execute(
                    f"UPDATE {table} SET {column} = 'mlflow-artifacts:' || substr({column}, ?) "
                    f"WHERE substr({column}, 1, ?) = ?",
                    (len(root) + 1, len(root) + 1, root + "/"),
                )
            left = connection.execute(
                f"SELECT {column} FROM {table} WHERE {column} LIKE 'file:%' OR {column} LIKE '/%'"
            ).fetchall()
            if left:
                raise ValueError(f"{table}.{column} has addresses outside of the store: {left[:3]}")
    # Moves all changes from the write-ahead log into the file, which is about to be renamed.
    mode = connection.execute("PRAGMA journal_mode = DELETE").fetchone()[0]
    connection.close()
    if mode != "delete":
        raise RuntimeError(f"{database} is still in use")


if __name__ == "__main__":
    import_store(Path(sys.argv[1]), Path(sys.argv[2]))
