"""Qwen3-4B, at the revision the source pins."""

_REVISION = "https://huggingface.co/Qwen/Qwen3-4B/resolve/1cfa9a7208912126459214e8b04321603b3df60c/"

MODEL_ASSETS = [{
    "path": "/opt/frontier/models/Qwen3-4B",
    "files": [
        {"path": path, "url": _REVISION + path, "size": size, "sha256": "sha256:" + sha256}
        for path, size, sha256 in [
            ("LICENSE", 11343, "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e"),
            ("config.json", 726, "8ba006f74fecfaaeb392872a60f4a480e7ec9860153d2e1b769ec81f9a147f8a"),
            ("generation_config.json", 239, "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2"),
            ("merges.txt", 1671853, "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5"),
            ("model-00001-of-00003.safetensors", 3957900840, "328a91d3122359d5547f9d79521205bc0a46e1f79a792dfe650e99fc2d651223"),
            ("model-00002-of-00003.safetensors", 3987450520, "6cd087b316306a68c562436b5492edbcf6e16c6dba3a1308279caa5a58e21ca5"),
            ("model-00003-of-00003.safetensors", 99630640, "e4bf436957184f4eeb86a80e9db394503f1f56446b2e6b7edeac5b81470f4ca1"),
            ("model.safetensors.index.json", 32819, "6dc0981b8829fead746441f68f38f24c5ca4a3a66351f652c26c6df0efc43ab2"),
            ("tokenizer.json", 11422654, "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
            ("tokenizer_config.json", 9732, "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101"),
            ("vocab.json", 2776833, "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"),
        ]
    ],
}]
