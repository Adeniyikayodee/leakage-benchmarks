# Analysis container.
#
# Phase 1 scope: the pure-Python stack only. The geospatial dependencies
# arrive with the terrain pipeline at Phase 4, and the TeX Live clean-room
# image for the arXiv compile test is separate and arrives at Phase 9.
#
#   docker build -t leakage-benchmarks:phase1 .
#   docker run --rm leakage-benchmarks:phase1

FROM python:3.13-slim

# Set before the interpreter starts. This is what makes set and dict iteration
# order stable between processes, which two byte-identical rebuilds need.
ENV PYTHONHASHSEED=0 \
    SOURCE_DATE_EPOCH=1735689600 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /work

COPY requirements.lock pyproject.toml README.md ./
RUN python -m pip install --no-cache-dir -r requirements.lock

COPY provclose ./provclose
COPY config ./config
COPY scripts ./scripts
COPY tests ./tests
COPY paper ./paper

RUN python -m pip install --no-cache-dir -e .

CMD ["sh", "-c", "python -m pytest -q && python scripts/style_lint.py"]
