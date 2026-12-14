# The Neuralese notes API (examples/server/api.nls) as a container for Render, Railway or any host that runs one.
#
#   docker build -f deploy/Dockerfile -t neuralese-api .
#   docker run --rm -p 8080:8080 neuralese-api
#
# The first stage installs the compiler and builds the server; the second holds only the program, the system's
# trusted certificates (for https requests the server makes) and nothing else, and runs as a user without rights.

FROM python:3.13-slim-bookworm AS build
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY pyproject.toml README.md LICENSE-MIT LICENSE-APACHE ./
COPY src src
COPY lib lib
COPY compiler compiler
COPY examples/server examples/server
RUN pip install --no-cache-dir . \
    && mkdir /out \
    && neuralese build examples/server/api.nls -o /out/api

FROM debian:bookworm-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --no-create-home app
COPY --from=build /out/api /usr/local/bin/api
USER app
ENV PORT=8080
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=3s CMD ["/usr/local/bin/api", "--check"]
CMD ["/usr/local/bin/api"]
