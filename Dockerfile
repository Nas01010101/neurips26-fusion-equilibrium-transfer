FROM python:3.12-slim-bookworm

ARG UV_VERSION=0.11.17
ENV OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    UV_LINK_MODE=copy

WORKDIR /app
RUN pip install --no-cache-dir "uv==${UV_VERSION}"
COPY pyproject.toml uv.lock ./
# The dev group pins pytest in uv.lock, which the default command runs.
RUN uv sync --locked --group dev
COPY . ./

CMD ["uv", "run", "--no-sync", "pytest", "-q"]
