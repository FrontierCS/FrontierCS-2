FROM eclipse-temurin@sha256:dbb43d81099eec91e0800226ed2296d03146ee7857165b95112372ad0d67e87f AS java25

FROM scratch AS llama-source
ADD https://github.com/ggml-org/llama.cpp.git#304665fe7ac957df95e3ff8c8c4ffdf92dd6ffa3 /llama.cpp

FROM nvidia/cuda@sha256:4b9ed5fa8361736996499f64ecebf25d4ec37ff56e4d11323ccde10aa36e0c43 AS llama-build
ARG DEBIAN_FRONTEND=noninteractive
RUN --mount=type=bind,source=fetch/apt_snapshot.sh,target=/context/fetch/apt_snapshot.sh \
    --mount=type=bind,source=fetch/apt_install.sh,target=/context/fetch/apt_install.sh \
    sh /context/fetch/apt_snapshot.sh noble 20261103T000000Z \
    && sh /context/fetch/apt_install.sh build-essential ca-certificates cmake git
COPY --from=llama-source /llama.cpp /src/llama.cpp
RUN cd /src/llama.cpp \
    && cmake -B build -DCMAKE_BUILD_TYPE=Release \
       -DGGML_NATIVE=OFF -DGGML_CUDA=ON -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON \
       -DCMAKE_CUDA_ARCHITECTURES=80 -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
       -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF \
       -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined \
    && cmake --build build --config Release --target llama-server -j"$(nproc)" \
    && install -d /app \
    && find build -name '*.so*' -exec cp -P {} /app \; \
    && install -m 0555 build/bin/llama-server /app/llama-server

FROM nvidia/cuda@sha256:4b9ed5fa8361736996499f64ecebf25d4ec37ff56e4d11323ccde10aa36e0c43 AS common

USER root
ARG DEBIAN_FRONTEND=noninteractive
# The source's packages less those that serve only its GPU runner's SSH session.
COPY pins/build-requirements.txt pins/requirements.txt /tmp/
RUN --mount=type=bind,source=fetch/apt_snapshot.sh,target=/context/fetch/apt_snapshot.sh \
    --mount=type=bind,source=fetch/apt_install.sh,target=/context/fetch/apt_install.sh \
    sh /context/fetch/apt_snapshot.sh noble 20261103T000000Z \
    && sh /context/fetch/apt_install.sh bash ca-certificates git libgomp1 python3 python3-venv tar \
    && /usr/bin/python3 -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version' \
    && test -x /usr/bin/unshare \
    && /usr/bin/python3 -m venv /opt/frontier/python \
    && /opt/frontier/python/bin/python -m pip --isolated --disable-pip-version-check install \
       --no-cache-dir --no-deps --require-hashes --only-binary=:all: -r /tmp/build-requirements.txt \
    && /opt/frontier/python/bin/python -m pip --isolated --disable-pip-version-check install \
       --no-cache-dir --no-deps --require-hashes --no-build-isolation -r /tmp/requirements.txt \
    && rm /tmp/build-requirements.txt /tmp/requirements.txt \
    && /opt/frontier/python/bin/python -c 'import yaml, editdistance, exrex, regex, timeout_decorator, tqdm, xeger'
RUN printf '%s\n' '#!/bin/sh' 'export PATH="/opt/frontier/python/bin:/opt/java/openjdk/bin:$PATH"' \
      'exec /opt/frontier/python/bin/python3 "$@"' > /opt/frontier/runtime-python \
    && chmod 0555 /opt/frontier/runtime-python \
    && install --directory --owner=65532 --group=65532 /frontier /workspace \
    && useradd --uid 65532 --user-group --no-create-home --home-dir /frontier --shell /bin/sh frontier-verifier

COPY --link --chmod=a+rX,a-w --from=java25 /opt/java/openjdk /opt/java/openjdk
COPY --link --chmod=a+rX,a-w --from=llama-build /app/ /app/

ENV JAVA_HOME=/opt/java/openjdk LD_LIBRARY_PATH=/app:/usr/local/cuda/lib64 \
    PATH=/opt/frontier/python/bin:/opt/java/openjdk/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
# libcuda.so.1 comes from the host's driver at run time, so check that every other library resolves.
RUN java -version 2>&1 | grep -q '"25' && ln -s /opt/java/openjdk/bin/java /usr/local/bin/java \
    && test -x /app/llama-server \
    && test -f /app/libggml-cuda.so \
    && ! for f in /app/llama-server /app/*.so; do ldd "$f"; done | grep 'not found' | grep -v 'libcuda\.so'

LABEL org.opencontainers.image.title="FrontierCS2 verifier lrr" \
      dev.frontier.problem-id="lrr" \
      dev.frontier.generator="frontiersmith2"

RUN ln --symbolic /pumpkin/out /frontier/output

COPY --from=task-tools /verifier/*.py /lib/edit_scope.py /lib/isolate.py \
    /lib/install_frontier_pth.py /opt/frontier/
COPY --chmod=a+rX,a-w repo /opt/frontier/task/pristine
COPY --chmod=a+rX,a-w generated/judge/config.yaml /opt/frontier/task/config.yaml
COPY generated/verifier/verifier.json /opt/frontier/verifier.json
COPY --chmod=a+rX,a-w datasets/train.json datasets/eval.json /opt/frontier/datasets/
RUN /opt/frontier/runtime-python /opt/frontier/install_frontier_pth.py /opt/frontier \
    && /opt/frontier/runtime-python -c 'import zstandard, yaml' \
    && printf '#!/bin/sh\nexec /opt/frontier/runtime-python /opt/frontier/verify.py "$@"\n' > /opt/frontier/verifier \
    && chmod 0444 /opt/frontier/verifier.json /opt/frontier/*.py \
    && chmod 0555 /opt/frontier /opt/frontier/verifier \
    && find /opt/frontier/task/pristine -type f -name '*.sh' -exec chmod 0555 {} + \
    && chmod a-w /opt/frontier/task /opt/frontier/task/pristine /opt/frontier/datasets

ENV HOME=/frontier PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /frontier

# The held-out regexes stay out of every layer of the train judge's image.
FROM common AS judge-train
COPY judge /judge
COPY train/trim.py /trim.py
RUN /opt/frontier/runtime-python /trim.py /judge \
    && echo "ec185093e1343b9d9d67f91a1dacf9d6e0143ba84c36b0de3d99bcd32592f8fd  /judge/workloads.json" | sha256sum --check --strict - \
    && ! grep --quiet heldout /judge/workloads.json

FROM common AS train
COPY --chmod=a+rX,a-w --from=judge-train /judge /opt/frontier/task
USER 65532:65532

FROM common AS eval
COPY --chmod=a+rX,a-w judge /opt/frontier/task
USER 65532:65532
