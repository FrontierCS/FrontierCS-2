<p align="center">
  <img src="docs/assets/frontiercs2.gif" alt="FrontierCS 2: A Benchmark for Computer Science R&amp;D" width="100%">
</p>
 
<p align="center">
  <a href="https://arxiv.org/abs/2610.29932">Paper</a> ·
  <a href="https://frontier-cs.org">Website</a> ·
  <a href="https://www.kaggle.com/benchmarks/frontiercs/frontiercs-2">Kaggle</a> ·
  <a href="https://frontier-cs.org/blog/">Blog</a> ·
  <a href="tasks">Tasks</a> ·
  <a href="https://huggingface.co/datasets/FrontierCS2/FrontierCS-2-runs">Runs</a> ·
  <a href="https://github.com/FrontierCS/Frontier-CS">FrontierCS 1.0</a> ·
  <a href="https://join.slack.com/t/frontiercs-org/shared_invite/zt-4dpo0sew2-c2FE0RPn2csApeDiXKKiEw">Slack</a> ·
  <a href="https://discord.gg/UhXzDTcey">Discord</a>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2610.29932"><img alt="arXiv 2610.29932" src="https://img.shields.io/badge/arXiv-2610.29932-0b57d0?logo=arxiv&logoColor=white"></a>
  <a href="tasks"><img alt="Tasks released: 48 / 150" src="https://img.shields.io/badge/tasks%20released-48%20%2F%20150-0b57d0"></a>
  <a href="tasks"><img alt="Domains: 13, more to be announced" src="https://img.shields.io/badge/domains-13%20%2B%20more%20TBA-0b57d0"></a>
  <a href="https://www.kaggle.com/benchmarks/frontiercs/frontiercs-2"><img alt="Leaderboard on Kaggle" src="https://img.shields.io/badge/leaderboard-Kaggle-0b57d0?logo=kaggle&logoColor=white"></a>
  <a href="https://huggingface.co/datasets/FrontierCS2/FrontierCS-2-runs"><img alt="Runs on Hugging Face" src="https://img.shields.io/badge/runs-Hugging%20Face-0b57d0?logo=huggingface&logoColor=white"></a>
  <a href="https://join.slack.com/t/frontiercs-org/shared_invite/zt-4dpo0sew2-c2FE0RPn2csApeDiXKKiEw"><img alt="Join our Slack" src="https://img.shields.io/badge/Slack-join%20us-0b57d0?logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyByb2xlPSJpbWciIHZpZXdCb3g9IjAgMCAyNCAyNCIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIj48dGl0bGU%2BU2xhY2s8L3RpdGxlPjxwYXRoIGZpbGw9IndoaXRlIiBkPSJNNS4wNDIgMTUuMTY1YTIuNTI4IDIuNTI4IDAgMCAxLTIuNTIgMi41MjNBMi41MjggMi41MjggMCAwIDEgMCAxNS4xNjVhMi41MjcgMi41MjcgMCAwIDEgMi41MjItMi41MmgyLjUydjIuNTJ6TTYuMzEzIDE1LjE2NWEyLjUyNyAyLjUyNyAwIDAgMSAyLjUyMS0yLjUyIDIuNTI3IDIuNTI3IDAgMCAxIDIuNTIxIDIuNTJ2Ni4zMTNBMi41MjggMi41MjggMCAwIDEgOC44MzQgMjRhMi41MjggMi41MjggMCAwIDEtMi41MjEtMi41MjJ2LTYuMzEzek04LjgzNCA1LjA0MmEyLjUyOCAyLjUyOCAwIDAgMS0yLjUyMS0yLjUyQTIuNTI4IDIuNTI4IDAgMCAxIDguODM0IDBhMi41MjggMi41MjggMCAwIDEgMi41MjEgMi41MjJ2Mi41Mkg4LjgzNHpNOC44MzQgNi4zMTNhMi41MjggMi41MjggMCAwIDEgMi41MjEgMi41MjEgMi41MjggMi41MjggMCAwIDEtMi41MjEgMi41MjFIMi41MjJBMi41MjggMi41MjggMCAwIDEgMCA4LjgzNGEyLjUyOCAyLjUyOCAwIDAgMSAyLjUyMi0yLjUyMWg2LjMxMnpNMTguOTU2IDguODM0YTIuNTI4IDIuNTI4IDAgMCAxIDIuNTIyLTIuNTIxQTIuNTI4IDIuNTI4IDAgMCAxIDI0IDguODM0YTIuNTI4IDIuNTI4IDAgMCAxLTIuNTIyIDIuNTIxaC0yLjUyMlY4LjgzNHpNMTcuNjg4IDguODM0YTIuNTI4IDIuNTI4IDAgMCAxLTIuNTIzIDIuNTIxIDIuNTI3IDIuNTI3IDAgMCAxLTIuNTItMi41MjFWMi41MjJBMi41MjcgMi41MjcgMCAwIDEgMTUuMTY1IDBhMi41MjggMi41MjggMCAwIDEgMi41MjMgMi41MjJ2Ni4zMTJ6TTE1LjE2NSAxOC45NTZhMi41MjggMi41MjggMCAwIDEgMi41MjMgMi41MjJBMi41MjggMi41MjggMCAwIDEgMTUuMTY1IDI0YTIuNTI3IDIuNTI3IDAgMCAxLTIuNTItMi41MjJ2LTIuNTIyaDIuNTJ6TTE1LjE2NSAxNy42ODhhMi41MjcgMi41MjcgMCAwIDEtMi41Mi0yLjUyMyAyLjUyNiAyLjUyNiAwIDAgMSAyLjUyLTIuNTJoNi4zMTNBMi41MjcgMi41MjcgMCAwIDEgMjQgMTUuMTY1YTIuNTI4IDIuNTI4IDAgMCAxLTIuNTIyIDIuNTIzaC02LjMxM3oiLz48L3N2Zz4%3D"></a>
  <a href="https://discord.gg/UhXzDTcey"><img alt="Join our Discord" src="https://img.shields.io/badge/Discord-join%20us-0b57d0?logo=discord&logoColor=white"></a>
</p>

FrontierCS 1.0 asked models to solve open-ended problems with continuous scores.
FrontierCS 2 asks whether an agent can push the research frontier beyond real,
published human work. Each task starts from a real research paper or artifact and
uses its published method as the reference to beat: the agent must read the
system, change a narrow part of it, measure, revise, and end up measurably better
than the human state of the art, within a fixed budget.

- **Repo-level.** Each task ships a real research artifact (a database engine, a
  compiler, a GPU kernel library, a training pipeline). The full repository gives
  context; a patch policy limits what the agent may edit.
- **Feedback-driven.** During its run the agent can submit candidates for
  *train* evaluation and read the task-approved metrics, without ever seeing the
  evaluator or the held-out workloads.
- **Hidden final evaluation.** The chosen answer is judged once, independently,
  on held-out workloads against the paper's own method as reference.
- **Paper-grounded.** Most tasks are built from a recent paper at venues such as
  VLDB, SIGMOD, NSDI, POPL, PLDI, PPoPP and SC.
- **Bounded and reproducible.** Every task pins its images by digest and declares
  its CPU, memory, GPU, time and evaluation budgets.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/task-mosaic-dark.png">
    <img src="docs/assets/task-mosaic.png" alt="The 48 FrontierCS 2 tasks, one illustration each, grouped by domain: MLSys 6, HPC 4, Architecture 3, Network 3, Theory 1, Bioinformatics 1, Machine Learning 9, Database 9, Programming Languages 4, Software Engineering 1, Cryptography 3, Security 2, Robotics 2" width="900">
  </picture>
</p>

**48 / 150 tasks released**, more to come. Each is a directory of [`tasks/`](tasks).

## How a task works

Each directory of `tasks/` is one task: a [Pumpkin][pumpkin] workflow that its `task.star`
declares. Pumpkin runs the agent and the judges in separate sandboxes, so the agent never sees the
evaluator or the held-out workloads. A run has three parts:

1. **Agent.** A harness, such as Codex or Claude Code, works on a model of your choice until the
   task's deadline, five hours by default. It reads the task's statement and edits a copy of the
   task's repository. On a GPU task it leases short-lived GPU runners.
2. **Train feedback.** The agent may submit to the train judge, which scores the submission on the
   development workloads and returns the metrics the task allows. Each task caps the number of
   train calls.
3. **Final judging.** The final judge scores the agent's last saved submission once, on the
   held-out workloads. An agent that saves no submission scores zero.

## Run a task

You need Linux on x86-64 with Git, Git LFS, Python 3, containerd and BuildKit.

On first use, `./pumpkin` downloads the Pumpkin release that `.pumpkinversion` pins and checks
its SHA-256. It needs no root and installs nothing system-wide. What it and a run leave on your
machine:

- `~/.cache/pumpkin/` (or `$XDG_CACHE_HOME/pumpkin/`): the downloaded release.
- `.pumpkin/` in this repository, which Git ignores: build state and each run's record.
- Container images and sandboxes of the tasks you run, in containerd and BuildKit.

You can delete the first two at any time: the next `./pumpkin` downloads the release again.
Deleting `.pumpkin/` also deletes your run records.

Write `~/.config/pumpkin/pumpkin.toml` so that Pumpkin builds images with BuildKit and runs every
sandbox on this machine's containerd daemon (with BuildKit's `[worker.containerd]` sharing the
same namespace):

```toml
[buildkit]
host = "unix:///run/buildkit/buildkitd.sock"

[containerd]
socket = "/run/containerd/containerd.sock"
namespace = "pumpkin"

[providers.local.containerd]
```

Then check a task and run it with the reference agent, which submits the task's reference
solution and needs no model. `<name>` is a directory of `tasks/`:

```console
$ git clone https://github.com/FrontierCS/FrontierCS-2.git && cd FrontierCS-2
$ ./pumpkin check tasks/<name>/task.star --arg agent=reference
$ ./pumpkin run tasks/<name>/task.star --arg agent=reference --wait
```

The run's summary gives its `score` and the path of its record.
`./pumpkin view --runs .pumpkin/runs` serves the records to your browser.

To run a harness, add an upstream that serves its model to `pumpkin.toml`, as
`./pumpkin help config` describes, and name both. `HARNESSES` in `lib/fcs.star` lists the
harnesses:

```console
$ ./pumpkin run tasks/<name>/task.star --arg agent=codex --arg model=gpt-6.1-terra --wait
```

A task whose judges call a model needs such an upstream even for the reference agent. A task that
needs a GPU or a particular CPU model does not run on local containerd: it needs EC2 or Modal.
`run` refuses a task that the configured providers cannot place, and says what is missing.

Pumpkin's guides cover the rest: [running and following runs][running], [models and
upstreams][models], [providers][providers] and [reading a run's record][record]. They describe
Pumpkin's latest release; `./pumpkin --help` describes the one pinned here.

[pumpkin]: https://github.com/FrontierCS/Pumpkin
[running]: https://github.com/FrontierCS/Pumpkin/blob/main/docs/running.md
[models]: https://github.com/FrontierCS/Pumpkin/blob/main/docs/models.md
[providers]: https://github.com/FrontierCS/Pumpkin/blob/main/docs/providers.md
[record]: https://github.com/FrontierCS/Pumpkin/blob/main/docs/record.md

## What is in the repository

- `tasks/<name>/`: one task: its `task.star`, the repository the agent starts from (`repo/`), its
  judge and datasets, and the recipes of its images.
- `lib/`: what the tasks share. `fcs.star` holds FrontierCS's conventions and `fcs_task`, which
  each `task.star` calls.
- `shared/`: the verifier components that the image recipes copy.
- `fetch/`: the helpers that recipes run to fetch what a digest pins.
- `pumpkin`, `.pumpkinversion`, `PUMPKIN.star`: the launcher, the release it runs, and the root of
  the tasks' `//` labels.
- `ci.py`: the checks every change must pass. It also needs `uv`, which runs Ruff and ty.

## Released runs

The formal runs are on Hugging Face at
[FrontierCS2/FrontierCS-2-runs](https://huggingface.co/datasets/FrontierCS2/FrontierCS-2-runs): one run per task and model,
48 tasks × 13 models, each with its score, verdict,
final patch (when one was submitted) and full agent trace.

## Citation

If you use FrontierCS 2, please cite:

```bibtex
@misc{mang2026frontiercs2,
  title     = {{FrontierCS} 2: A Benchmark for Computer Science {R\&D}},
  author    = {Qiuyang Mang and Wenhao Chai and Runyuan He and Dongruixuan Li and Zihan Zheng and
               Yujun He and Xuanyi Zhou and Hao Wang and Siddhant Ray and Bo Peng and Ruyi Ji and
               Shuo Yang and Haocheng Xi and Boru Chen and Xinyang David Han and Melissa Pan and
               Mayank Mishra and Boxi Yu and Sijia Liu and Kerem Akillioglu and Yi Pan and
               Zirui Wang and Mert Cemri and Diogo Antunes and Yichuan Wang and
               Aiwei Ivy Zhang and Zhenyang Chen and Qizheng Zhang and Kaiyuan Liu and
               Wenyuan Huang and Sherry Ruan and Shu Liu and Dacheng Li and Zerui Cheng and
               Zeyu Shen and Shang Zhou and Hanfei Chen and Yuzhong Zhang and Bohan Lyu and
               Qu Ao and Han Zheng and Chonghe Jiang and Jingzhuo Hu and Xiaokun Chen and
               Kunjun Li and Zhiqing Zhong and Haoye Tian and Tong Zhao and Yunzhong He and
               Hanchen Li and Ofir Press and Jiantao Jiao and Kunle Olukotun and
               Karthik R. Narasimhan and Jingbo Shang and Koushik Sen and Matei Zaharia and
               Alex Dimakis and Ion Stoica and Joseph E. Gonzalez and Alvin Cheung},
  year      = {2026},
  eprint    = {2610.29932},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url       = {https://arxiv.org/abs/2610.29932}
}
```

and FrontierCS:

```bibtex
@inproceedings{mang2026frontiercs,
  title     = {{FrontierCS}: Evolving Challenges for Evolving Intelligence},
  author    = {Mang, Qiuyang and Chai, Wenhao and Li, Zhifei and others},
  booktitle = {Proceedings of the International Conference on Machine Learning},
  year      = {2026}
}
```

## License

FrontierCS 2 is released under [CC BY 4.0](LICENSE). Each task keeps the license
of the upstream artifact it is built from: the research code, models and datasets
inside a task directory, and anything its images download, stay under their own
licenses.

## Sponsors

<p align="center">
  <a href="https://modal.com"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/sponsors/modal-dark.svg"><img src="docs/assets/sponsors/modal.svg" alt="Modal" height="30"></picture></a>
&nbsp;&nbsp;
  <a href="https://www.laude.org"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/sponsors/laude-institute-dark.png"><img src="docs/assets/sponsors/laude-institute.png" alt="Laude Institute" height="34"></picture></a>
&nbsp;&nbsp;
  <a href="https://scale.com"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/sponsors/scale-dark.svg"><img src="docs/assets/sponsors/scale.svg" alt="Scale AI" height="26"></picture></a>
&nbsp;&nbsp;
  <a href="https://www.kaggle.com"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/sponsors/kaggle-dark.svg"><img src="docs/assets/sponsors/kaggle.svg" alt="Kaggle" height="28"></picture></a>
&nbsp;&nbsp;
  <a href="https://snorkel.ai"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/sponsors/snorkel-dark.svg"><img src="docs/assets/sponsors/snorkel.svg" alt="Snorkel AI" height="28"></picture></a>
&nbsp;&nbsp;
  <a href="https://joinhandshake.com"><img src="docs/assets/sponsors/handshake.png" alt="Handshake AI" height="28"></a>
</p>

We give special thanks to [Modal](https://modal.com) for its strong support of
this work, including the compute resources it sponsored. We also thank the
[Laude Institute](https://www.laude.org)'s Slingshot program and
[Scale AI](https://scale.com) for compute credits and community support, and
[Kaggle](https://www.kaggle.com), [Snorkel AI](https://snorkel.ai), and
[Handshake AI](https://joinhandshake.com) for sponsoring FrontierCS.
