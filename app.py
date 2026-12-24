"""Launch the Math2Code Milestone 4 web UI.

Usage:
    python app.py
    python app.py --port 8765
"""

import argparse
import os

import uvicorn

from src.ui.app import app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Math2Code web UI.")
    parser.add_argument("--host", default=os.environ.get("MATH2CODE_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("MATH2CODE_PORT", "8000")))
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
