import logging
import uvicorn
from api.server import create_app

def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO), format="%(asctime)s | %(levelname)-7s | %(name)-16s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

setup_logging()
app = create_app()

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False, timeout_graceful_shutdown=1)
