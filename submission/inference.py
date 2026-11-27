# grand challenge entry point
from owl import constants as C
from owl.inference import Predictor, run as run_case


def init_model():
    return Predictor(C.MODEL_PATH)


def run(model):
    result = run_case(model, C.INPUT_PATH, C.OUTPUT_PATH)
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(run(model=init_model()))
