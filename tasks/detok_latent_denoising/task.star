"""Supply the l-DeTok tokenizer's latent corruption and masked-token behaviour for better, faster reconstructions."""

load("//lib/fcs.star", "A100_80", "GPU_RUNNER", "fcs_task", "paper")
load("//tasks/detok_latent_denoising/models.star", "MODEL_ASSETS")

fcs_task(
    agent = {"cpu_millis": 3000, "memory_bytes": 12 * GiB},
    agent_lease = {
        "machine": GPU_RUNNER | {"gpu": A100_80},
        "instances": 1,
        "instance_seconds": 5400,
        "cumulative_seconds": 5400,
        "commands": 1024,
        "transfer_bytes": 8 * MiB,
        "assets": MODEL_ASSETS,
    },
    judge = GPU_RUNNER | {"gpu": A100_80},
    judge_assets = {"train": MODEL_ASSETS, "eval": MODEL_ASSETS},
    train_calls = 6,
    train_cumulative_seconds = 32400,
    judge_timeout_seconds = 5400,
    submission_max_bytes = 256 * KiB,
    visible_metrics = {
        "development_mean_ordinary_quantized_png_psnr_db": (
            "Candidate ordinary-model PSNR after PNG\n" +
            "  quantization, in dB; mean over workloads."
        ),
        "development_mean_ema_quantized_png_psnr_db": (
            "Candidate EMA-model PSNR after PNG quantization,\n" +
            "  in dB; mean over workloads."
        ),
        "development_mean_ordinary_quantized_png_lpips": (
            "Candidate ordinary-model LPIPS (v0.1, VGG16)\n" +
            "  after PNG quantization, unitless; mean over workloads."
        ),
        "development_mean_ema_quantized_png_lpips": (
            "Candidate EMA-model LPIPS (v0.1, VGG16) after PNG\n" +
            "  quantization, unitless; mean over workloads."
        ),
        "development_mean_method_process_wall_seconds": (
            "Candidate method-process wall time (training, plus\n" +
            "  decoding time beyond the reference's decoding),\n" +
            "  in seconds; mean over workloads."
        ),
    },
    contexts = {"runtime": "runtime/Dockerfile"},
    source = [
        paper(
            "https://arxiv.org/abs/2507.15856",
            title = "Latent Denoising Makes Good Tokenizers",
            venue = "ICLR 2026",
            summary = "Train a more robust image tokenizer by denoising latent tokens.",
        ),
    ],
    display_name = "Robust Image Tokenizer",
    category = "Machine Learning",
)
