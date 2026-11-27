# grand challenge container
FROM --platform=linux/amd64 pytorch/pytorch:2.13.0-cuda12.6-cudnn9-runtime AS owl_algorithm

ENV PYTHONUNBUFFERED=1

RUN groupadd -r user && useradd -m --no-log-init -r -g user user
USER user

WORKDIR /opt/app

RUN python -m venv --system-site-packages --without-pip /home/user/venv
ENV PATH="/home/user/venv/bin:$PATH"

COPY --chown=user:user submission/requirements.txt /opt/app/
RUN python -m pip install --no-cache-dir --no-color --requirement /opt/app/requirements.txt

COPY --chown=user:user pyproject.toml /opt/app/owl/
COPY --chown=user:user src /opt/app/owl/src
RUN python -m pip install --no-cache-dir --no-color /opt/app/owl

COPY --chown=user:user submission/app.py /opt/app/
COPY --chown=user:user submission/inference.py /opt/app/

LABEL org.grand-challenge.api-method="invoke"

ENTRYPOINT ["python", "app.py"]
