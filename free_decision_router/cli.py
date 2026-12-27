import argparse

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the free decision router")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8788)
    args = parser.parse_args()
    uvicorn.run("free_decision_router.app:app", host=args.host, port=args.port)
