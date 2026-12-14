"""Build RAGEN's multi-turn PPO training batches from a language-model agent's Sokoban interactions."""

load("//lib/fcs.star", "A100_80", "GPU_RUNNER", "fcs_task", "paper")

# The candidate machine's companion container `ctx`, which runs the submission's trajectory
# construction (and the reference's) behind judge/ctx_rpc.py: the PPO process in the machine's
# own container imports none of it, so the inference engine, its sampling and the run's
# configuration stay the starter's. It has no GPU (Modal's companions have none).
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
    },
    judge = {"cpu_millis": 3000, "memory_bytes": 12 * GiB},
    judge_leases = {
        "candidate": {
            "trusted": False,
            "machine": GPU_RUNNER | {"gpu": A100_80},
            "instances": 2,
            "instance_seconds": {"train": 1800, "eval": 1800},
            "transfer_bytes": 8 * MiB,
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
