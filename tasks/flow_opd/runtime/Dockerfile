FROM scratch AS models
ADD --checksum=sha256:e740eb522521827cc83da3ba33e1c70ccfd9b3cf7d9a24a420ce4ca5ebb8794f https://huggingface.co/datasets/FrontierCS2/FrontierCS-2-assets/resolve/5eb62383ed966908fe33b646d1319f6d07492257/paddleocr/en_PP-OCRv3_det_infer.tar /models/ocr/en_PP-OCRv3_det_infer.tar
ADD --checksum=sha256:d5ae153a6fbdacd5776543d3194c4258154ed6f83467d55de1cc345f7dd20322 https://huggingface.co/datasets/FrontierCS2/FrontierCS-2-assets/resolve/5eb62383ed966908fe33b646d1319f6d07492257/paddleocr/en_PP-OCRv4_rec_infer.tar /models/ocr/en_PP-OCRv4_rec_infer.tar
ADD --checksum=sha256:507352585040d035da3b1e6374694ad679a850acb0a36a8d0d47984176357717 https://huggingface.co/datasets/FrontierCS2/FrontierCS-2-assets/resolve/5eb62383ed966908fe33b646d1319f6d07492257/paddleocr/ch_ppocr_mobile_v2.0_cls_infer.tar /models/ocr/ch_ppocr_mobile_v2.0_cls_infer.tar

FROM python:3.10.21-slim-bookworm@sha256:2559be987fd64d61badbdafd303ea58a9ccab36d6c3c08bce219e762177d2eca

ARG DEBIAN_FRONTEND=noninteractive
RUN --mount=type=bind,source=fetch/apt_install.sh,target=/context/fetch/apt_install.sh \
    rm --force /etc/apt/sources.list /etc/apt/sources.list.d/* \
    && printf 'Types: deb\nURIs: https://snapshot.debian.org/archive/debian/%s\nSuites: bookworm bookworm-updates\nComponents: main\nSigned-By: /usr/share/keyrings/debian-archive-keyring.gpg\n\nTypes: deb\nURIs: https://snapshot.debian.org/archive/debian-security/%s\nSuites: bookworm-security\nComponents: main\nSigned-By: /usr/share/keyrings/debian-archive-keyring.gpg\n' \
       20260922T180000Z 20260922T180000Z > /etc/apt/sources.list.d/debian.sources \
    && printf 'Acquire::Check-Valid-Until "false";\nAcquire::Retries "10";\nAcquire::Retries::Delay::Maximum "60";\n' > /etc/apt/apt.conf.d/80-frontier-snapshot \
    && sh /context/fetch/apt_install.sh bash git tar ca-certificates libgl1 libglib2.0-0 libgomp1 libsm6 libxext6 libxrender1

COPY runtime/requirements.txt /opt/flow-opd/requirements.txt
RUN --mount=type=bind,source=pins/requirements.txt,target=/context/pins/requirements.txt \
    python -m pip install --no-cache-dir --require-hashes --no-deps --requirement /context/pins/requirements.txt

# The Stability AI Community License requires whoever distributes the model to carry it and the attribution.
ADD --checksum=sha256:9b60b9d0411f54d4087484ad4acf28ca6fd9f6a84c30ddacb04de2c623254749 https://huggingface.co/datasets/FrontierCS2/FrontierCS-2-assets/resolve/69cb388c97f9ffbd015fc932f8283a529581c618/stable-diffusion-3.5-medium/LICENSE.md /opt/flow-opd/STABILITY-AI-LICENSE.md
COPY runtime/NOTICE /opt/flow-opd/NOTICE
COPY --from=models /models /opt/frontier/models
COPY runtime/integrity-manifest.json runtime/integrity-progress.json /opt/frontier/models/
RUN --mount=type=bind,source=runtime/check_models.py,target=/context/check_models.py \
    python /context/check_models.py /opt/frontier/models
RUN find /opt/frontier/models -type d -exec chmod 0555 {} + \
    && find /opt/frontier/models -type f -exec chmod 0444 {} + \
    && chmod 0555 /opt/frontier \
    && chmod --recursive a+rX /opt/flow-opd
ENV FRONTIER_MODEL_ROOT=/opt/frontier/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1
RUN python -c "import torch, torchvision, diffusers, transformers, accelerate, peft, paddleocr, paddle; print(torch.__version__)"
RUN --mount=type=bind,source=fetch/apt_install.sh,target=/context/fetch/apt_install.sh \
    sh /context/fetch/apt_install.sh openssh-server libnss-wrapper procps
