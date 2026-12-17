# A companion holds no asset, so its image carries the model's files less the weights for the tokenizer.
FROM scratch AS tokenizer
ADD --link --checksum=sha256:832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/7ae557604adf67be50417f59c2c2f167def9a775/LICENSE /LICENSE
ADD --link --checksum=sha256:18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45 https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/7ae557604adf67be50417f59c2c2f167def9a775/config.json /config.json
ADD --link --checksum=sha256:e558847a8b4402616f1273797b015104dc266fe4b520056fca88823ba8f8ebe6 https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/7ae557604adf67be50417f59c2c2f167def9a775/generation_config.json /generation_config.json
ADD --link --checksum=sha256:599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3 https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/7ae557604adf67be50417f59c2c2f167def9a775/merges.txt /merges.txt
ADD --link --checksum=sha256:c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539 https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/7ae557604adf67be50417f59c2c2f167def9a775/tokenizer.json /tokenizer.json
ADD --link --checksum=sha256:5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583 https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/7ae557604adf67be50417f59c2c2f167def9a775/tokenizer_config.json /tokenizer_config.json
ADD --link --checksum=sha256:ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910 https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/7ae557604adf67be50417f59c2c2f167def9a775/vocab.json /vocab.json

FROM runtime

USER root
RUN useradd --uid 1000 --user-group --no-create-home --home-dir /workspace --shell /bin/bash ubuntu \
    && install --directory --owner=1000 --group=1000 /workspace

LABEL org.opencontainers.image.title="FrontierCS2 ctx companion ragen_multi_turn_rl" \
      dev.frontier.problem-id="ragen_multi_turn_rl"

COPY --link --chmod=a+rX,a-w --from=tokenizer / /opt/frontier/models/qwen2.5-0.5b-instruct/

USER 1000:1000
ENV HOME=/workspace TMPDIR=/workspace PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /workspace
