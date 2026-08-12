# Analysis container.
#
# The pure-Python stack. The geospatial dependencies belong to the terrain
# pipeline and are installed separately.
#
# docker build -t leakage-benchmarks .
# docker run --rm leakage-benchmarks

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

CMD ["python", "-m", "pytest", "-q"]
