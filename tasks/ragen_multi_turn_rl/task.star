"""Build RAGEN's multi-turn PPO training batches from a language-model agent's Sokoban interactions."""

load("//lib/fcs.star", "A100_80", "GPU_RUNNER", "fcs_task", "paper")
load("//tasks/ragen_multi_turn_rl/models.star", "MODEL_ASSETS")

# Runs the submission's trajectory construction apart from the PPO process, so the inference
# engine and the run's configuration stay the starter's. Modal's companions have no GPU.
CTX = {
    "name": "ctx",
    "image": image("ctx/Dockerfile", context = ".", contexts = {"runtime": image("runtime/Dockerfile", context = ".", mount = {"fetch": "//fetch"})}),
    "user": {"uid": 1000, "gid": 1000},
    "cwd": "/workspace",
}

fcs_task(
    agent = {"cpu_millis": 3000, "memory_bytes": 12 * GiB},
    agent_lease = {
        "machine": GPU_RUNNER | {"gpu": A100_80},
        "instances": 1,
        "instance_seconds": 1800,
        "cumulative_seconds": 1800,
        "commands": 1024,
        "transfer_bytes": 8 * MiB,
        "assets": MODEL_ASSETS,
    },
    judge = {"cpu_millis": 3000, "memory_bytes": 12 * GiB},
    judge_leases = {
        "candidate": {
            "trusted": False,
            "machine": GPU_RUNNER | {"gpu": A100_80},
            "instances": 2,
            "instance_seconds": {"train": 1800, "eval": 1800},
            "transfer_bytes": 8 * MiB,
            "assets": MODEL_ASSETS,
            "pod": {"train": {"companions": [CTX]}, "eval": {"companions": [CTX]}},
        },
    },
    train_calls = 3,
    train_cumulative_seconds = 5400,
    judge_timeout_seconds = 1800,
    submission_max_bytes = 256 * KiB,
    visible_metrics = {
        "success_rate": (
            "Candidate fraction of trajectories ending with every box on a target, from 0\n" +
            "  to 1; mean over rollout groups."
        ),
        "average_episodic_reward": (
            "Candidate mean undiscounted sum of genuine environment rewards per\n" +
            "  trajectory; mean over rollout groups."
        ),
    },
    contexts = {"runtime": "runtime/Dockerfile"},
    source = [
        paper(
            "https://arxiv.org/abs/2504.20073",
            title = "RAGEN: Understanding Self-Evolution in LLM Agents via Multi-Turn Reinforcement Learning",
            venue = "arXiv 2025",
            summary = (
                "Build correct multi-turn trajectory batches for RAGEN PPO training of " +
                "language-model agents."
            ),
        ),
    ],
    display_name = "Multi-turn Trajectory Batches",
    category = "Machine Learning",
)
