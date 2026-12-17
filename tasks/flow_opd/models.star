"""Models that the agent's leased H100 and both judges hold read-only below /opt/frontier/models."""

def _files(revision, files):
    return [
        {"path": path, "url": revision + path, "size": size, "sha256": "sha256:" + sha256}
        for path, size, sha256 in files
    ]

MODEL_ASSETS = [
    {
        # Hugging Face serves this model only to a signed-in account, so it comes from FrontierCS's unmodified copy.
        "path": "/opt/frontier/models/stable-diffusion-3.5-medium",
        "files": _files(
            "https://huggingface.co/datasets/FrontierCS2/FrontierCS-2-assets/resolve/69cb388c97f9ffbd015fc932f8283a529581c618/stable-diffusion-3.5-medium/",
            [
                ("LICENSE.md", 11726, "9b60b9d0411f54d4087484ad4acf28ca6fd9f6a84c30ddacb04de2c623254749"),
                ("README.md", 12100, "076c5b3ce1cb9bd33751656cac2b094b6ab93212a82624dab5405f4596737f7a"),
                ("model_index.json", 706, "b5e97ca0d3c0cd9a1e3ed91a71bbdd489de7941b23fe038b3aaa9acf36fd1543"),
                ("scheduler/scheduler_config.json", 141, "677e1ed36ca0de4ac8cc766ca58869e8649673d5f1d47eb8f8aef511a18ae8f7"),
                ("text_encoder/config.json", 574, "3ae637e6409ed10c125e13b935461060d629ee069eea7cb8c3e9eee26b01ff1a"),
                ("text_encoder/model.safetensors", 247323896, "71e183d11db0c6b6282a4d9e0abb74125edc8692393e89ed8ee5571005f35cb1"),
                ("text_encoder_2/config.json", 570, "786ac791f8ae2168eca583978d89e97b704579e4873a2ca36e2d8b5af561f625"),
                ("text_encoder_2/model.safetensors", 1389382176, "ec310df2af79c318e24d20511b601a591ca8cd4f1fce1d8dff822a356bcdb1f4"),
                ("text_encoder_3/config.json", 740, "9035948b0904c536918a88b5d984a52cfca26a5c57efa9e90149790cf38c151e"),
                ("text_encoder_3/model-00001-of-00002.safetensors", 4994582104, "4f2751ceeb2a96edd693e539dc5d6bba0b8d3814f49a9b3798403a0cec4b2e3d"),
                ("text_encoder_3/model-00002-of-00002.safetensors", 4530066248, "f63154532130422309532ff56f11945fbea8266c958e3133e8e5aef85c6293c7"),
                ("text_encoder_3/model.safetensors.index.json", 19885, "3bacec0f0cf392399d4a385908f67dd73df99c9e9cfee669f148858ba9fbdb0a"),
                ("tokenizer/merges.txt", 524619, "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a"),
                ("tokenizer/special_tokens_map.json", 588, "2cdb3b8331a60c92fc1e55a13e9fd61fd2293c5a51275fdcccd62b780052530e"),
                ("tokenizer/tokenizer_config.json", 705, "6bdcee9ccce2a16ca2b4c0c5ed00b42c50ea225f4472a8c4c1e963a2902c2881"),
                ("tokenizer/vocab.json", 1059962, "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349"),
                ("tokenizer_2/merges.txt", 524619, "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a"),
                ("tokenizer_2/special_tokens_map.json", 576, "c4dbb96da703fb38f10ccf0490df2fd476811c5a3e71b7e0189cffeed3224e25"),
                ("tokenizer_2/tokenizer_config.json", 856, "e70eb3e2b85a508e32bb81c32c13fc3f2b015548ca469b94627c2f32e445cba1"),
                ("tokenizer_2/vocab.json", 1059962, "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349"),
                ("tokenizer_3/special_tokens_map.json", 2543, "7a1985a994c41886db38c719d2a3d2f40606663cc19d7c5d6a85d349320e06d2"),
                ("tokenizer_3/spiece.model", 791656, "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86"),
                ("tokenizer_3/tokenizer.json", 2424035, "652ffdfc379606bad8edfb653f92dcf28e2e5dbf1cdfe50d685d29b2cad12dd6"),
                ("tokenizer_3/tokenizer_config.json", 20617, "83b3e7737eef754efca607d9f580798cc35457daa96052cc60179f095a375c14"),
                ("transformer/config.json", 524, "b6ea8128277df286573ce1937c36ce42a5a84e976331091ffccb1d05893dc299"),
                ("transformer/diffusion_pytorch_model.safetensors", 4939433672, "f81eb93a348be218af757dd095cbda45090380d9bbda91049442e0e40bb4cc95"),
                ("vae/config.json", 809, "58557f2439dfa867450caef425b5d11160be8aa9c34d60dbf23a94a6a94cb060"),
                ("vae/diffusion_pytorch_model.safetensors", 167666902, "8f53304a79335b55e13ec50f63e5157fee4deb2f30d5fae0654e2b2653c109dc"),
            ],
        ),
    },
    {
        "path": "/opt/frontier/models/SD3.5M-FlowGRPO-Text",
        "files": _files(
            "https://huggingface.co/jieliu/SD3.5M-FlowGRPO-Text/resolve/1a0e6426ac8b8f53347ac66d0d544a1fc2253791/",
            [
                ("README.md", 1410, "e57cc6e82babc575a586e5cb5a2c777f7199d61b908d3bb2425269f3ed303cf1"),
                ("adapter_config.json", 882, "3498723f85aa83d755415ff899840ed12708835222e5bea3bc3f320f35ced3b3"),
                ("adapter_model.safetensors", 75156544, "a82776def305a94d7caa3f7164852bab70c749a5a3ec6de3ab5ee7b5e2d9427e"),
            ],
        ),
    },
]
