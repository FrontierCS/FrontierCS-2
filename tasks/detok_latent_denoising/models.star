"""Model files that each judge and the agent's GPU runners hold read-only at /opt/frontier/models."""

def _file(path, url, size, sha256):
    return {"path": path, "url": url, "size": size, "sha256": "sha256:" + sha256}

MODEL_ASSETS = [{"path": "/opt/frontier/models", "files": [
    _file(
        "detok/detok-BB-gamm3.0-m0.7.pth",
        "https://huggingface.co/jjiaweiyang/l-DeTok/resolve/8e6475697ac1505fe39d35221836f55e4fbc6ce5/detok-BB-gamm3.0-m0.7.pth",
        3040937682,
        "8e0790fd04a2f70db764db0ecea56ad844a2587062eded1ce8c7b34a654638df",
    ),
    _file(
        "lpips/vgg.pth",
        "https://github.com/toshas/torch-fidelity/releases/download/v0.2.0/weights-vgg16-lpips.pth",
        7289,
        "a78928a0af1e5f0fcb1f3b9e8f8c3a2a5a3de244d830ad5c1feddc79b8432868",
    ),
    _file(
        "torch/hub/checkpoints/convnext_small-0c510722.pth",
        "https://download.pytorch.org/models/convnext_small-0c510722.pth",
        201014929,
        "0c510722adfd92966a2bd72b92f785ca05966bbac03cafe2f7a90b1f54bfab9a",
    ),
    _file(
        "torch/hub/checkpoints/vgg16-397923af.pth",
        "https://download.pytorch.org/models/vgg16-397923af.pth",
        553433881,
        "397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0",
    ),
    _file(
        "torch/hub/checkpoints/weights-inception-2015-12-05-6726825d.pth",
        "https://github.com/toshas/torch-fidelity/releases/download/v0.2.0/weights-inception-2015-12-05-6726825d.pth",
        95628359,
        "6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2",
    ),
]}]
