# ───────── LodeRouter 容器镜像 ─────────
# 构建：docker build -t loderouter .
# 运行：docker run --rm -p 8080:8080 -v "$PWD/config:/data" loderouter
#
# 上游服务不在容器里时用 host.docker.internal（Linux 需 --add-host=host.docker.internal:host-gateway），
# 并在 config.json 里把 host 改成 0.0.0.0、base_url 指向宿主机。

FROM ubuntu:24.04 AS build

ARG TARGETARCH
ARG ORT_VERSION=1.20.1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential cmake ninja-build libssl-dev curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN set -eux; \
    case "${TARGETARCH:-amd64}" in \
        amd64) ort_arch=x64 ;; \
        arm64) ort_arch=aarch64 ;; \
        *) echo "unsupported arch: ${TARGETARCH}" >&2; exit 1 ;; \
    esac; \
    curl -fsSL "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-linux-${ort_arch}-${ORT_VERSION}.tgz" \
        -o /tmp/onnxruntime.tgz; \
    tar -xzf /tmp/onnxruntime.tgz -C /opt; \
    mv "/opt/onnxruntime-linux-${ort_arch}-${ORT_VERSION}" /opt/onnxruntime; \
    rm /tmp/onnxruntime.tgz

WORKDIR /src
COPY . .

# Vela 3.1 judge (int8 encoder + decision head weights)
RUN set -eux; \
    mkdir -p /models/vela/onnx; \
    base="https://modelscope.cn/models/vllm-sr/vela3.1-pico-150m/resolve/master"; \
    curl -fsSL "$base/onnx/encoder_q8_xdown.onnx" -o /models/vela/onnx/encoder_q8_xdown.onnx; \
    curl -fsSL "$base/tokenizer.json" -o /models/vela/tokenizer.json; \
    curl -fsSL "$base/config.json" -o /models/vela/config.json; \
    curl -fsSL "$base/model.safetensors" -o /models/vela/model.safetensors

RUN cmake -S . -B build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -Donnxruntime_DIR=/opt/onnxruntime/lib/cmake/onnxruntime \
    && cmake --build build

FROM ubuntu:24.04

RUN apt-get update \
    && apt-get install -y --no-install-recommends libssl3 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=build /src/build/LodeRouter /usr/local/bin/LodeRouter
COPY --from=build /opt/onnxruntime/lib/libonnxruntime.so* /usr/local/lib/
COPY --from=build /models/vela /usr/local/share/LodeRouter/vela

ENV LODEROUTER_CONFIG=/data/config.json
ENV LODE_VELA_DIR=/usr/local/share/LodeRouter/vela
ENV LD_LIBRARY_PATH=/usr/local/lib

RUN mkdir -p /data
VOLUME ["/data"]
EXPOSE 8080

ENTRYPOINT ["LodeRouter"]
CMD ["serve", "--host", "0.0.0.0"]
