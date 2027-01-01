"""``python -m lorascope.api`` starts the server. See docs/api.md for its settings."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import uvicorn

from lorascope.api.app import create_app
from lorascope.api.middleware import configure_logging
from lorascope.api.settings import get_settings


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Serve the analysis API.")
    parser.add_argument(
        "--openapi", type=Path, metavar="FILE", help="write the OpenAPI schema and stop"
    )
    arguments = parser.parse_args(argv)
    settings = get_settings()
    app = create_app(settings)
    if arguments.openapi is not None:
        arguments.openapi.parent.mkdir(parents=True, exist_ok=True)
        arguments.openapi.write_text(json.dumps(app.openapi(), indent=2) + "\n", encoding="utf-8")
        return
    configure_logging(settings.log_level)
    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        log_config=None,  # uvicorn's own messages become JSON lines, too
        access_log=False,  # TimingMiddleware logs the requests
        log_level=settings.log_level,
    )


if __name__ == "__main__":
    main()
