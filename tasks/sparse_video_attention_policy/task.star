"""Design a sparse-attention policy for Sparse VideoGen text-to-video diffusion that keeps the video's quality while reducing GPU time."""

load("//lib/fcs.star", "GPU_RUNNER", "H100", "fcs_task", "paper", "ubuntu_agent")
load("//tasks/sparse_video_attention_policy/images.star", "gpu_runner_image", "gpu_verifier_image", "reference_image")
load("//tasks/sparse_video_attention_policy/models.star", "MODEL_ASSETS")

fcs_task(
    agent_recipe = ubuntu_agent("ca-certificates git python3 tar", executable = "*.sh"),
    agent_runner_image = gpu_runner_image,
    reference_image = reference_image,
    verifier_image = gpu_verifier_image,
    agent = {"cpu_millis": 3000, "memory_bytes": 12 * GiB},
    agent_env = ["FRONTIER_GPU_SECONDS=18000"],
    agent_lease = {
        "machine": GPU_RUNNER | {"gpu": H100},
        "instances": 1,
        "instance_seconds": 18000,
        "cumulative_seconds": 54000,
        "commands": 1024,
        "transfer_bytes": 512 * MiB,
        "assets": MODEL_ASSETS,
    },
    # One workload worker per H100; together their models exceed one runner's memory.
    judge = {
        "cpu_millis": 4 * GPU_RUNNER["cpu_millis"],
        "memory_bytes": 4 * GPU_RUNNER["memory_bytes"],
        "gpu": {"count": 4, "model": H100["model"]},
    },
    judge_env = ["FRONTIER_VERIFIER_GPU_COUNT=4"],
    judge_assets = {"train": MODEL_ASSETS, "eval": MODEL_ASSETS},
    train_calls = 25,
    train_cumulative_seconds = 225000,
    judge_timeout_seconds = 12600,
    submission_max_bytes = 256 * KiB,
    visible_metrics = {
        "e2e_latency_seconds": (
            "Candidate latency per train workload, in seconds. Each metric list is\n" +
            "  sorted independently; positions match neither other metrics nor workloads."
        ),
        "psnr_db": (
            "Candidate PSNR per train workload, in dB, sorted; an exact match is reported as\n" +
            "  \"positive_infinity\"."
        ),
        "ssim": "Candidate SSIM per train workload, sorted.",
        "lpips": "Candidate LPIPS per train workload, sorted.",
    },
    source = [
        paper(
            "https://arxiv.org/abs/2603.08982",
            title = "SVG-EAR: Parameter-Free Linear Compensation for Sparse Video Generation via Error-aware Routing",
            venue = "ECCV 2026",
            summary = (
                "Design a sparse-attention policy for Sparse VideoGen text-to-video diffusion " +
                "that preserves quality while reducing GPU time."
            ),
        ),
    ],
    display_name = "Sparse Video Attention Policy",
    category = "MLSys",
)
