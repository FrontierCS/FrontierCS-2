"""Models that each GPU runner holds read-only below /opt/frontier/models."""

def _files(revision, files):
    return [
        {"path": path, "url": revision + path, "size": size, "sha256": "sha256:" + sha256}
        for path, size, sha256 in files
    ]

MODEL_ASSETS = [
    {
        "path": "/opt/frontier/models/point-maze",
        "files": _files(
            "https://huggingface.co/knightnemo/nanowm-b2-dino-wm-point-maze-30k/resolve/b84303b7151cbd1836841c3a87bf095e1015b150/",
            [
                ("README.md", 1806, "f13f836da91323ba6fdc53bac23d60afa427e70a347584338602e0b4f7df115b"),
                ("config.yaml", 2784, "e621080ad71fb9c1fe14f0874652c276347f42c19d0a020d0c1732867cf9c1a3"),
                ("model.safetensors", 634416296, "86ac17ff150da027618476817ca48708014de6f5d8d09277fe352e2584f54f28"),
            ],
        ),
    },
    {
        # diffusers loads the safetensors file in preference to the `.bin`, which is left out.
        "path": "/opt/frontier/models/sd-vae",
        "files": _files(
            "https://huggingface.co/stabilityai/sd-vae-ft-mse/resolve/31f26fdeee1355a5c34592e401dd41e45d25a493/",
            [
                ("README.md", 6844, "8ac69483c18a45d0fee531e08b6ede97ee9b4c79e875659c1b0e6a5903ca3400"),
                ("config.json", 547, "92d3dfb746fca211a2c9e019e285f8597412211728dce3c5bcf4eda0f2d62e7e"),
                ("diffusion_pytorch_model.safetensors", 334643276, "a1d993488569e928462932c8c38a0760b874d166399b14414135bd9c42df5815"),
            ],
        ),
    },
    {
        "path": "/opt/frontier/models/torch",
        "files": [{
            "path": "hub/checkpoints/vgg16-397923af.pth",
            "url": "https://download.pytorch.org/models/vgg16-397923af.pth",
            "size": 553433881,
            "sha256": "sha256:397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0",
        }],
    },
]
