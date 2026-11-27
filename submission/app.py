# inference server for grand challenge
import logging
from contextlib import asynccontextmanager

import inference
import uvicorn
from fastapi import FastAPI, Response, status
from uvicorn.config import LOGGING_CONFIG

MODEL = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global MODEL
    MODEL = inference.init_model()
    yield
    MODEL = None


app = FastAPI(lifespan=lifespan)


@app.get("/health")
async def health():
    if MODEL is None:
        return Response(status_code=status.HTTP_503_SERVICE_UNAVAILABLE)
    return Response(status_code=status.HTTP_200_OK)


@app.post("/invoke")
async def invoke():
    inference.run(MODEL)
    return Response(status_code=status.HTTP_201_CREATED)


class MaxLevelFilter(logging.Filter):
    def __init__(self, max_level):
        super().__init__()
        self.max_level = max_level

    def filter(self, record):
        return record.levelno <= self.max_level


def _get_log_config():
    log_config = LOGGING_CONFIG.copy()
    log_config["filters"] = {
        "info_only": {
            "()": "__main__.MaxLevelFilter",
            "max_level": logging.INFO,
        }
    }
    log_config["handlers"]["default"]["filters"] = ["info_only"]
    log_config["handlers"]["default"]["stream"] = "ext://sys.stdout"
    log_config["handlers"]["error"] = {
        "class": "logging.StreamHandler",
        "formatter": "default",
        "stream": "ext://sys.stderr",
        "level": "WARNING",
    }
    log_config["loggers"]["uvicorn.error"] = {
        "handlers": ["default", "error"],
        "level": "INFO",
        "propagate": False,
    }
    return log_config


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=4743, log_config=_get_log_config())
