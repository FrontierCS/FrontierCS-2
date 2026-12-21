"""FrontierCS's shared task conventions and `fcs_task`, which writes a task's workflow."""

load("//lib/codex-catalog/entries.star", "codex_entry")
load("//lib/harness/agy/agy.star", "agy")
load("//lib/harness/claude_code/claude_code.star", "claude_code")
load("//lib/harness/codex/codex.star", "codex")
load("//lib/harness/pi/pi.star", "pi")
load("//lib/harness/qwen_code/qwen_code.star", "qwen_code")
load("//lib/harness/zcode/zcode.star", "zcode")
load("//lib/verify.star", "PAYLOAD", "final_call", "train_call")

# A key of `HARNESSES`, or `reference` to submit the task's reference solution with no model.
AGENT = arg("agent", str, default = "codex")

# The `name` of a model in the machine's configuration. Required for a harness.
MODEL = arg("model", str, default = None)

# Defaults to the harness's `effort` in `HARNESSES`.
EFFORT = arg("effort", str, default = None)

# Codex only. `native` tool forms reach only some upstreams (OpenAI's own); through any other,
# Codex has no shell or file tools and exits at once. `functions` works everywhere.
TOOLS = arg("tools", str, default = "functions")

# `effort` is the one FrontierCS evaluated each harness at; `keywords` are harness-specific arguments.
HARNESSES = {
    "codex": {
        "function": codex,
        "effort": "xhigh",
        "keywords": {"tools": TOOLS, "catalog_entry": codex_entry(MODEL)},
    },
    "claude-code": {
        "function": claude_code,
        "effort": "max",
        "keywords": {"max_output_tokens": 128000},
    },
    "zcode": {
        "function": zcode,
        # Half of the 262144 output tokens that z.ai's endpoint takes at most.
        "effort": "max",
        "keywords": {"context_tokens": 1048576, "max_output_tokens": 131072},
    },
    "qwen-code": {
        "function": qwen_code,
        # Qwen 3.8 Max answers with at most 131072 output tokens.
        "effort": "high",
        "keywords": {
            "context_tokens": 1000000,
            "max_output_tokens": 131072,
            "extra_body": {"temperature": 1, "enable_thinking": True},
        },
    },
    "agy": {
        "function": agy,
        # Speaks the Gemini API itself, so it keeps the thought signatures Gemini asks back. Its
        # route allows the agent's model alone and refuses agy's helper models.
        "effort": "high",
        "keywords": {},
    },
    "pi": {
        "function": pi,
        "effort": "high",
        "keywords": {"context_tokens": 1048576, "max_output_tokens": 1048576},
    },
}

# Defaults to `WALL_TIME_SECONDS`.
DEADLINE = arg("deadline_seconds", int, default = None)

# Defaults to the task's `judge_timeout_seconds` plus transfer time.
TRAIN_TIMEOUT = arg("train_call_timeout_seconds", int, default = None)

WALL_TIME_SECONDS = 18000

# How long the agent may keep running after its final submission is accepted.
FINALIZE_GRACE_SECONDS = 60

# Each verifier image runs as this user, which owns /frontier.
VERIFIER_USER = {"uid": 65532, "gid": 65532}

# The base image's `ubuntu`, which owns /workspace.
AGENT_USER = {"uid": 1000, "gid": 1000}

FINAL_HELP = "Save or replace your submission. Set finalize=true to lock it and end your work. Returns stored or accepted."

TRAIN_HELP = (
    "Evaluate a submission tar on training workloads. " +
    "See Feedback in /frontier/task/README.md for the returned public score and metrics."
)

# Added by the shared verifier to every result's `metrics`.
VERIFIER_METRICS = ["score_unbounded", "beat_spec_progress", "rejected"]

FETCH = {"fetch": "//fetch"}

# Train calls judge in `train`, the final submission in `eval`.
MODES = ["train", "eval"]

SELECTORS = {
    "train": "/opt/frontier/datasets/train.json",
    "eval": "/opt/frontier/datasets/eval.json",
}

SUBMISSION_MEMBER = "payload/solution.patch"

AGENT_DIR = "agent-base"
AGENT_RECIPE = AGENT_DIR + "/Dockerfile"

# Joins the agent's README; the agent's recipe names this image `readme`.
AGENT_README = "//lib/agent-readme"
VERIFIER_RECIPE = "verifier/Dockerfile"

# Values of a machine's `gpu`, `cpu_features` and `cpu_model`, as `nvidia-smi` and
# `/proc/cpuinfo` name them.
H100 = {"count": 1, "model": "NVIDIA H100 80GB HBM3"}
A100_80 = {"count": 1, "model": "NVIDIA A100-SXM4-80GB"}
X86_64_V2 = ["sse4_1", "ssse3"]
X86_64_V3 = ["avx2", "bmi2", "fma", "abm", "movbe"]
AVX512 = ["avx512f", "avx512dq", "avx512bw"]
XEON_8375C = "Intel(R) Xeon(R) Platinum 8375C CPU @ 2.90GHz"

# A smaller GPU sandbox gets judges killed for memory or past their profile's runner bound.
GPU_RUNNER = {"cpu_millis": 8000, "memory_bytes": 64 * GiB}

GPU_TYPES = {"H100": H100, "A100-80GB": A100_80}
AGENT_GPU_COUNTS = [1, 2]

GPU_RUNNER_ROLE = "gpu_runner"
GPU_GRANT = "gpu"

# The agent's `frontier-gpu` command and skill; its recipe names the agent's image `agent-base`.
FRONTIER_GPU = "//lib/frontier-gpu"

# The base URL of an OpenAI client for a role's model routes.
MODEL_BASE_URL = MODEL_URL + "/v1"

# Every test sandbox's `workdir` is below this.
RUNNER_HOME = "/workspace"

# The reference agent only copies a file and calls `sandboxctl`, so it never holds a specialised
# machine.
REFERENCE_NEEDS = {"cpu_millis": 1000, "memory_bytes": 512 * MiB}

PROMPT_START = """Solve the evaluation task in /frontier/task/README.md. Use /.pumpkin/bin/sandboxctl for the
grant guide's commands.

Before doing any task work, read that file completely. It gives the train and final archive
layout, scoring rules and feedback. Work in /workspace. Use the train grant to evaluate your
patch, inspect its score and remaining calls, and iterate while useful. Save your first usable
archive with the final grant and replace it when you have a better answer.
"""

GPU_PROMPT = """
This task supports Agent GPU execution: read the `frontier-gpu` skill at
/opt/frontier/candidate/skills/frontier-gpu/SKILL.md and use its
create/push/exec/pull/delete workflow, with /opt/frontier/candidate/bin/frontier-gpu,
within the task's GPU budget. Use `frontier-gpu quota` to check the GPU seconds and
commands left before debugging.
"""

PROMPT_END = """
When the answer is ready, submit its archive with finalization enabled exactly once as your
last platform action, then exit. Web search is disabled; use only local task files and tools.
"""

REFERENCE_HEAD = """set -eu
ctl=/.pumpkin/bin/sandboxctl
member=""" + SUBMISSION_MEMBER + """
mkdir --parents "$(dirname "$member")"
"""
REFERENCE_PATCH = 'cp /opt/frontier/task/reference.patch "$member"\n'
EMPTY_PATCH = ': > "$member"\n'

NOOP_PATCH_SUFFIXES = [".py", ".sh", ".yaml", ".yml", ".toml"]

# `noop_patch_file` goes into a shell command.
NOOP_PATCH_SHELL = [" ", "\t", "\n", "\"", "'", "`", "$", "\\", ";", "&", "|", "<", ">", "(", ")", "*", "?", "[", "]", "{", "}", "!", "#", "~"]

# `pristine/` is read-only, so the copies are written with `cat`, not `cp`, and go below the
# working directory because the agent's `/tmp` may be read-only. `diff` exits 1 when files differ.
NOOP_PATCH = """work="$PWD/noop-work"
mkdir --parents "$work/a/$(dirname {file})" "$work/b/$(dirname {file})"
cat /opt/frontier/task/pristine/{file} > "$work/a/{file}"
cat /opt/frontier/task/pristine/{file} > "$work/b/{file}"
printf '\\n# Unchanged: the starting point, as the reference run submits it.\\n' >> "$work/b/{file}"
(cd "$work" && diff --unified --label a/{file} --label b/{file} a/{file} b/{file}) > "$member" || test $? -eq 1
"""
REFERENCE_TAIL = """tar --create --file=reference.tar --format=ustar --sort=name --mtime='UTC 1970-01-01' \\
    --owner=0 --group=0 "$member"
"$ctl" call train reference.tar --wait {seconds} || {{
    code=$?
    test "$code" -eq 2 || exit "$code"
}}
exec "$ctl" call final reference.tar --arg finalize=true
"""

URL_SPACE = [" ", "\t", "\n"]
HEX_DIGITS = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "a", "b", "c", "d", "e", "f"]

YEARS = (1900, 2100)

CATEGORIES = [
    "Arch",
    "Bioinformatics",
    "Crypto",
    "Database",
    "HPC",
    "MLSys",
    "Machine Learning",
    "Network",
    "Programming Language",
    "Robotics",
    "Security",
    "Software Engineering",
    "Theory",
]

def _text(what, value, instead = "give one, or leave it out"):
    if not value.replace(" ", ""):
        fail("{} is empty: {}".format(what, instead))
    return value

def _url(what, url):
    if not url.startswith("https://"):
        fail("{} is `{}`: give its https:// address".format(what, url))
    if "." not in url.split("/")[2] or [c for c in URL_SPACE if c in url]:
        fail("{} is `{}`: give one URL, `https://<host>/<path>`, with no space".format(what, url))
    return url

def _authors(authors):
    if authors == []:
        fail("`paper()`'s `authors` is empty: give the authors' names, or leave it out")
    if [name for name in authors if not name.replace(" ", "")]:
        fail("`paper()`'s `authors` holds an empty name: give each author's name as the paper writes it")
    return authors

def _year(year):
    if year != int(year):
        fail("`paper()`'s `year` is `\"{}\"`: give it as an int, as `year = {}`".format(year, int(year)))
    if year < YEARS[0] or year > YEARS[1]:
        fail("`paper()`'s `year` is {}: give the year the paper appeared, from {} to {}".format(year, YEARS[0], YEARS[1]))
    return year

def _doi(doi):
    prefix = doi.split("/")[0]
    if doi.startswith("https://") or not prefix.startswith("10.") or prefix == "10." or doi == prefix or doi.endswith("/") or [c for c in URL_SPACE if c in doi]:
        fail("`paper()`'s `doi` is `{}`: give the DOI itself, `10.<registrant>/<suffix>`, as `10.1145/3729303`".format(doi))
    return doi

def paper(url, *, title = None, venue = None, authors = None, year = None, doi = None, summary = None):
    """The paper a task comes from, for `fcs_task`'s `source`.

    Args:
      url: an `https://` address.
      title: the paper's title.
      venue: as `PLDI 2025`.
      authors: names in the paper's order.
      year: an int.
      doi: as `10.1145/3729303`, not a URL.
      summary: what the task makes of the paper.

    Returns:
      A `source` entry.
    """
    return {
        "of": paper,
        "url": _url("`paper()`'s URL", url),
        "title": title if title == None else _text("`paper()`'s `title`", title),
        "venue": venue if venue == None else _text("`paper()`'s `venue`", venue),
        "authors": authors if authors == None else _authors(authors),
        "year": year if year == None else _year(year),
        "doi": doi if doi == None else _doi(doi),
        "summary": summary if summary == None else _text("`paper()`'s `summary`", summary),
    }

def artifacts(url, *, commit = None, license = None):
    """The code a task's paper published, for `fcs_task`'s `source`.

    Args:
      url: the repository's `https://` address.
      commit: the full ID of the commit the task builds on.
      license: an SPDX identifier, as `MIT`.

    Returns:
      A `source` entry.
    """
    _url("`artifacts()`'s URL", url)
    if commit != None:
        # Starlark has no `len` of a string: splitting at a digit gives one piece more than the
        # digit occurs. Other characters go uncounted.
        digits = len([piece for digit in HEX_DIGITS for piece in commit.split(digit)]) - len(HEX_DIGITS)
        if digits not in [40, 64] or [c for c in URL_SPACE if c in commit]:
            fail("`artifacts()`'s `commit` is `{}`: give the commit's full ID, 40 hexadecimal digits in lower case (64 in a SHA-256 repository)"
                .format(commit))
        if commit in url:
            fail("`artifacts()`'s URL `{}` holds its commit: give the repository's own URL, and the commit as `commit`"
                .format(url))
    if license != None and (not license.replace(" ", "") or [c for c in URL_SPACE if c in license]):
        fail("`artifacts()`'s `license` is `{}`: give its SPDX identifier, as `MIT` or `Apache-2.0`".format(license))
    return {"of": artifacts, "url": url, "commit": commit, "license": license}

SOURCE_KINDS = [paper, artifacts]

def _check_source(source):
    # Starlark has no `type()`; an entry that is no dict fails at `.get`.
    if "of" in source:
        fail("`source` is one value: give a list of them, as `source = [paper(\"https://…\")]`")
    made = [entry for entry in source if entry.get("of") not in SOURCE_KINDS]
    if made:
        keys = ", ".join(["`" + key + "`" for key in sorted(made[0].keys())])
        fail("`source` holds a dict of {}, which neither `paper()` nor `artifacts()` made: write `paper(\"https://…\")` or `artifacts(\"https://…\", commit = \"…\")`"
            .format(keys or "no key"))
    return source

def _verifier(name, image, mode, dataset, needs, sessions, model_routes, model_budget, env, assets):
    target = {
        "cwd": "/pumpkin/home",
        "env": [
            "FRONTIER_VERIFICATION_MODE=" + mode,
            "FRONTIER_DATASET_PATH=" + dataset,
            "FRONTIER_PAYLOAD_PATH=" + PAYLOAD,
            "FRONTIER_RESULT_PATH=/frontier/output/result.json",
            "FRONTIER_EVIDENCE_PATH=/frontier/output/evidence/evidence.tar.zst",
        ] + env,
        "sessions": sessions,
    }
    if model_routes:
        models = [model for entry in model_routes for model in entry["models"]]
        target = target | {
            "env": target["env"] + ["FRONTIER_MAX_MODEL_REQUESTS=" + str(MAX_MODEL_REQUESTS)],
            "egress": {"model": _route(name, model_routes, models, model_budget)},
        }
    role = {
        "name": name,
        "image": image,
        "user": VERIFIER_USER,
        "needs": needs,
        "runtime": {"target": target},
    }
    return role | {"assets": assets} if assets else role

def _route(role, entries, models, microusd):
    """`entries` with `models` split into budgeted entries of their own; a budget bounds one entry."""
    if microusd == None:
        return entries
    kept = [entry | {"models": [m for m in entry["models"] if m not in models]} for entry in entries]
    split = [
        entry | {"models": [m for m in entry["models"] if m in models], "budget": {"microusd": microusd}}
        for entry in entries
        if [m for m in entry["models"] if m in models]
    ]
    if len(split) > 1:
        fail("`model_budgets` gives `{}` a budget over models of the APIs {}: a budget bounds one entry of one API, so give the role's budgeted models of one API"
            .format(role, ", ".join(["`" + entry["api"] + "`" for entry in split])))
    return [entry for entry in kept if entry["models"]] + split

def _harness(base, needs, gpu, model_routes, model_budget, env):
    if MODEL == None:
        fail("`--arg model` is not given, and the agent is `{}`: give the model it works on".format(AGENT))
    entry = HARNESSES[AGENT]
    prompt = PROMPT_START + (GPU_PROMPT if gpu else "") + PROMPT_END
    if AGENT not in ["codex", "claude-code"]:
        prompt = "Read your grant guide with `/.pumpkin/bin/sandboxctl ops --text`.\n\n" + prompt
    harness = entry["function"](
        base,
        model = MODEL,
        effort = EFFORT or entry["effort"],
        workspace = "/workspace",
        prompt = prompt,
        finalize_grace_seconds = FINALIZE_GRACE_SECONDS,
        **entry["keywords"]
    )
    if gpu:
        env = env + ["FRONTIER_GPU_GRANT=" + GPU_GRANT, "FRONTIER_GPU_TYPE=" + gpu["type"], "FRONTIER_GPU_COUNT=" + str(gpu["count"])]
    agent = harness["runtime"]["agent"]
    if AGENT == "claude-code":
        agent = agent | {"prepend_grant_help": True}
    command = agent["command"] | {"env": agent["command"]["env"] + env}
    models = [model for entry in model_routes for model in entry["models"]]
    route = _route("agent", _routes(agent["egress"]["model"], model_routes), models, model_budget)
    return {
        "name": "agent",
        "image": harness["image"],
        "user": AGENT_USER,
        "needs": needs,
        "runtime": {"agent": agent | {"command": command, "egress": {"model": route}}},
    }

def _routes(harness_routes, model_routes):
    apis = [entry["api"] for entry in harness_routes]
    merged = [
        entry | {"models": entry["models"] + [
            model
            for other in model_routes
            if other["api"] == entry["api"]
            for model in other["models"]
            if model not in entry["models"]
        ]}
        for entry in harness_routes
    ]
    return merged + [entry for entry in model_routes if entry["api"] not in apis]

def _session(name, runner, lease, help):
    fields = {key: value for key, value in lease.items() if key not in ["machine", "trusted", "assets", "image", "pod"]}
    return {"name": name, "help": help, "session": {"runner": runner} | fields}

def _runner(name, image, user, machine, assets = [], pod = {}):
    role = {
        "name": name,
        "image": image,
        "user": user,
        "needs": machine,
        "runtime": {"runner": {"cwd": RUNNER_HOME} | pod},
    }
    return role | {"assets": assets} if assets else role

def _agent_gpu(agent, agent_lease):
    if "gpu" in agent:
        fail("`agent` has a `gpu`: the agent leases its GPU runners, so give the GPU in `agent_lease`'s `machine`")
    if agent_lease == None:
        return None
    leased = agent_lease["machine"].get("gpu") or {}
    types = [name for name, gpu in GPU_TYPES.items() if gpu["model"] == leased.get("model")]
    if not types:
        fail("`agent_lease`'s `machine` has no GPU that an agent leases: give it a `gpu` of {}"
            .format(", ".join(GPU_TYPES.keys())))
    if leased.get("count") not in AGENT_GPU_COUNTS:
        fail("`agent_lease`'s `machine` has a `gpu` of count {}: give a count of {}"
            .format(leased.get("count"), " or ".join([str(c) for c in AGENT_GPU_COUNTS])))
    return {"type": types[0], "count": leased["count"]}

def _check_judge_lease(name, lease, timeouts):
    if lease.get("trusted") not in [True, False]:
        fail("judge lease `{}` gives no `trusted` of True or False: say whether its machine may run the judge's image"
            .format(name))
    seconds = lease["instance_seconds"]
    if not seconds or [mode for mode in seconds if mode not in MODES]:
        fail("judge lease `{}`'s `instance_seconds` gives {}: give one for each mode whose judge leases it, of {}"
            .format(name, ", ".join(sorted(seconds)) or "none", " and ".join(MODES)))
    long = [mode for mode in MODES if mode in seconds and (seconds[mode] <= 0 or seconds[mode] > timeouts[mode])]
    if long:
        fail("judge lease `{}`'s `instance_seconds` for {} is {}: give one from 1 to the judge's timeout, {}"
            .format(name, long[0], seconds[long[0]], timeouts[long[0]]))
    return lease

def _reference(image, reference_patch, noop_patch_file, deadline_seconds):
    if reference_patch:
        patch = REFERENCE_PATCH
    elif noop_patch_file:
        patch = NOOP_PATCH.format(file = noop_patch_file)
    else:
        patch = EMPTY_PATCH
    script = REFERENCE_HEAD + patch + REFERENCE_TAIL.format(seconds = deadline_seconds)
    return {
        "name": "agent",
        "image": image,
        "user": VERIFIER_USER,
        "needs": REFERENCE_NEEDS,
        "runtime": {"agent": {
            "command": {
                "argv": ["/bin/sh", "-c", script],
                "cwd": "/frontier",
            },
            "finalize_grace_seconds": FINALIZE_GRACE_SECONDS,
        }},
    }

# The slowest transfer to and from a judge's sandbox, in bytes a second. A GPU sandbox is on Modal,
# whose first transfer can run under 75 kB a second; others are on EC2, over 15 MB a second.
GPU_SANDBOX_BYTES_PER_SECOND = 70000
CPU_SANDBOX_BYTES_PER_SECOND = 15000000

# Pumpkin's bound on a file a body gets.
RESULT_MAX_BYTES = 1 * MiB

def _moved_seconds(machine, payload_max_bytes):
    # A call's timeout covers transfers; `judge_timeout_seconds` covers only the verifier's run.
    rate = GPU_SANDBOX_BYTES_PER_SECOND if "gpu" in machine else CPU_SANDBOX_BYTES_PER_SECOND
    moved = payload_max_bytes + RESULT_MAX_BYTES
    return (moved + rate - 1) // rate

def _seconds(name, given, default):
    if given == None:
        return default
    if given <= 0:
        fail("`--arg {}` is {}: give a number of seconds above 0, or none for the task's own"
            .format(name, given))
    return given

PYTORCH_KERNEL_AGENT = ("//lib/pytorch-kernel-agent", {})
UBUNTU_AGENT_FAMILY = "//lib/ubuntu-agent"
UBUNTU_VERIFIER_FAMILY = "//lib/ubuntu-verifier"
UBUNTU_BASES = {UBUNTU_AGENT_FAMILY: "agent-base", UBUNTU_VERIFIER_FAMILY: "verifier-base"}

def ubuntu_agent(packages, executable = ""):
    """`packages` is space-separated apt packages; `executable` a `find -name` pattern for starter executables."""
    return (UBUNTU_AGENT_FAMILY, {"APT_PACKAGES": packages, "REPO_EXECUTABLE": executable})

def ubuntu_verifier(packages):
    """`packages` is space-separated apt packages."""
    return (UBUNTU_VERIFIER_FAMILY, {"APT_PACKAGES": packages})

def _task_tools():
    return image("Dockerfile", context = "//lib/task-tools", mount = {"shared": "//shared"})

def _ubuntu_base(name):
    return image("Dockerfile", context = "//lib/" + name, mount = {"shared": "//shared"})

def ubuntu_agent_base(_tools):
    return _ubuntu_base("agent-base")

def ubuntu_verifier_image(recipe, *, context = ".", mount = FETCH, target = None, contexts = {}):
    """Builds a package recipe whose `VERIFIER_BASE` arg names the shared Ubuntu verifier image."""
    return image(
        recipe,
        context = context,
        mount = mount,
        target = target,
        args = {"VERIFIER_BASE": "frontier-verifier-base"},
        contexts = contexts | {"frontier-verifier-base": _ubuntu_base("verifier-base")},
    )

def package_agent(base):
    """The package's agent Dockerfile, with `base(tools)` as its `AGENT_BASE` image."""
    return (AGENT_RECIPE, base)

def _family_image(family, contexts, sources, package_context):
    directory, args = family
    name = UBUNTU_BASES.get(directory)
    if name:
        contexts = contexts | {"frontier-" + name: _ubuntu_base(name)}
    if package_context:
        sources = {at: src for at, src in sources.items() if at != src} | {"family": directory}
    return image(
        "family/Dockerfile" if package_context else "Dockerfile",
        context = "." if package_context else directory,
        mount = FETCH | sources,
        args = args | {"TASK_ID": package_name().split("/")[-1]},
        contexts = contexts,
    )

def fcs_task(
        *,
        agent,
        judge,
        train_calls,
        train_cumulative_seconds,
        judge_timeout_seconds,
        submission_max_bytes,
        source,
        display_name,
        visible_metrics: dict[str, str] = {},
        category = None,
        agent_lease = None,
        agent_model_routes = [],
        agent_env = [],
        judge_leases = {},
        judge_model_routes = [],
        judge_env = [],
        judge_assets = {},
        model_budgets = {},
        final_timeout_seconds = None,
        datasets = SELECTORS,
        mode_stages = True,
        contexts = {},
        context_images = {},
        agent_recipe = None,
        agent_runner_image = None,
        reference_image = None,
        verifier_image = image,
        verifier_base = None,
        package_context = False,
        reference_patch = True,
        noop_patch_file = None):
    """Writes the workflow of the FrontierCS task in the entry file's package.

    A machine is a Pumpkin role's `needs`: `cpu_millis`, `memory_bytes`, and optionally `gpu`,
    `cpu_features` and `cpu_model` (see the constants above). A lease is a Pumpkin session's fields
    plus `machine`, its runners' machine, and optional `assets`, which each runner holds read-only.

    Args:
      agent: the agent's machine, with no GPU.
      judge: both judges' machine; with a GPU, usually `GPU_RUNNER`'s size.
      train_calls: how many train calls the agent may make.
      train_cumulative_seconds: the train judge's time over all calls.
      judge_timeout_seconds: each judge call's timeout, excluding transfer time.
      submission_max_bytes: the largest submission.
      visible_metrics: public train metric names, in display order, mapped to descriptions for
        the agent's Feedback section. Train calls return only these and `VERIFIER_METRICS`.
      source: a list of `paper(…)` and `artifacts(…)`, or `[]`. Like `display_name` and
        `category`, for readers only.
      display_name: the task's name.
      category: one of `CATEGORIES`.
      agent_lease: the GPU runners a harness agent leases through `frontier-gpu`. Its `machine`
        has `AGENT_GPU_COUNTS` GPUs of `GPU_TYPES`, usually at `GPU_RUNNER`'s size.
      agent_model_routes: routes a harness agent's own programs call besides the harness's, as
        `[{"api": "chat", "models": [M]}]`, reached at `MODEL_BASE_URL` with any key.
      agent_env: `NAME=value` entries for a harness agent's command.
      judge_leases: maps each judge command sandbox's name to its lease, which also gives
        `trusted` and `instance_seconds`, which maps each mode whose judge leases it to at most
        that judge's timeout. A trusted machine runs the judge's image; an untrusted one runs the
        agent's base image, which holds no judge file. `image` overrides either. `pod` maps a
        mode to the runner's `companions` and `links`.
      judge_model_routes: routes both judges' programs call, as for `agent_model_routes`.
      judge_env: `NAME=value` entries for both judges.
      judge_assets: maps `train` or `eval` to the assets its judge holds read-only, such as model
        weights. Keep files only the final judge may read out of `train`.
      model_budgets: maps `agent`, `train_judge` or `final_judge` to the most its routes above may
        cost over the run, in microdollars (`15 * USD`). The agent's excludes the harness's own
        models. A budget's models must be of one API.
      final_timeout_seconds: defaults to `judge_timeout_seconds`.
      datasets: each mode's selector path in the verifier's image.
      mode_stages: whether each judge builds the verifier recipe's stage named for its mode,
        rather than its last stage.
      contexts: maps an image name the recipes use to the package recipe that builds it.
      context_images: more named image contexts.
      agent_recipe: a shared agent recipe, or a `package_agent`. Without one, the package's
        agent Dockerfile names its own base.
      agent_runner_image: builds the GPU runner image from the agent's base image.
      reference_image: builds a trusted image for the reference agent, with /frontier writable and
        its patch or starter file under /opt/frontier/task. Defaults to the train verifier image.
      verifier_image: the image constructor for the package's verifier Dockerfile.
      verifier_base: a shared verifier stage that the package recipe names `verifier-base`.
      package_context: build the verifier from the package root, for extra source trees or
        package-wide .dockerignore rules.
      reference_patch: whether the judge holds `reference.patch` for the reference agent. Without
        one, the reference agent submits an empty patch, or a comment appended to
        `noop_patch_file` where the judge refuses an empty patch.
      noop_patch_file: a starter file in the task's edit scope that reads `#` as a comment.
    """
    if noop_patch_file != None:
        if reference_patch:
            fail("`noop_patch_file` is given with `reference_patch`: the reference agent submits one patch, give one of them")
        if not [x for x in NOOP_PATCH_SUFFIXES if noop_patch_file.endswith(x)]:
            fail("`noop_patch_file` is `{}`: its suffix is not one of a language that reads `#` as a comment: give a file that ends in {}"
                .format(noop_patch_file, ", ".join(NOOP_PATCH_SUFFIXES)))
        shell = [c for c in NOOP_PATCH_SHELL if c in noop_patch_file]
        if shell or [n for n in noop_patch_file.split("/") if n in ["", ".", ".."]]:
            fail("`noop_patch_file` is `{}`: give a relative path of file names, with no empty, `.` or `..` name and no character that a shell reads"
                .format(noop_patch_file))
    _check_source(source)
    _text("`display_name`", display_name, "give the task's name")
    if category != None and category not in CATEGORIES:
        fail("`category` is `{}`: give one of {}".format(category, ", ".join(["`" + c + "`" for c in CATEGORIES])))
    gpu = _agent_gpu(agent, agent_lease)
    routes = {"agent": agent_model_routes, "train_judge": judge_model_routes, "final_judge": judge_model_routes}
    unknown = [role for role in model_budgets if role not in routes]
    if unknown:
        fail("`model_budgets` names `{}`: give a budget of `agent`, `train_judge` or `final_judge`".format(unknown[0]))
    modeless = [mode for mode in judge_assets if mode not in MODES]
    if modeless:
        fail("`judge_assets` names `{}`: give the assets of a mode, {}".format(modeless[0], " or ".join(MODES)))
    unrouted = [role for role in model_budgets if not routes[role]]
    if unrouted:
        fail("`model_budgets` gives `{}` a budget, but its model routes are empty: give them, or remove the budget"
            .format(unrouted[0]))

    timeouts = {"train": judge_timeout_seconds, "eval": final_timeout_seconds or judge_timeout_seconds}
    judge_leases = {name: _check_judge_lease(name, lease, timeouts) for name, lease in judge_leases.items()}
    built = {name: image(recipe, mount = FETCH) for name, recipe in contexts.items()} | context_images
    tools = _task_tools()
    built = built | {"task-tools": tools}
    recipe, directory, sources = VERIFIER_RECIPE, ".", FETCH
    verifier_contexts = built
    if verifier_base != None:
        common = _family_image(verifier_base, {"task-tools": tools}, {
            "repo": "repo",
            "datasets": "datasets",
            "judge-config": "generated/judge",
            "verifier-config": "generated/verifier",
        }, package_context)
        verifier_contexts = built | {"verifier-base": common}
        if not package_context:
            recipe, directory, sources = "Dockerfile", "verifier", {"judge": "judge"}
    images = {
        mode: verifier_image(recipe, context = directory, mount = sources, target = mode if mode_stages else None, contexts = verifier_contexts)
        for mode in MODES
    }
    deadline_seconds = _seconds("deadline_seconds", DEADLINE, WALL_TIME_SECONDS)
    gpu_roles, gpu_grants = [], []
    untrusted = [name for name, lease in judge_leases.items() if not lease["trusted"] and "image" not in lease]
    base = None
    if AGENT in HARNESSES or untrusted:
        readme = image(
            "Dockerfile",
            context = AGENT_README,
            mount = {"task": AGENT_DIR},
            args = {"PUBLIC_METRICS": json.encode(visible_metrics.items())},
        )
        agent_contexts = built | {"readme": readme}
        if agent_recipe == None or agent_recipe[0] == AGENT_RECIPE:
            args = {}
            if agent_recipe != None:
                build_base = agent_recipe[1]
                agent_contexts = agent_contexts | {"frontier-agent-base": build_base(tools)}
                args = {"AGENT_BASE": "frontier-agent-base"}
            base = image(AGENT_RECIPE, mount = FETCH, args = args, contexts = agent_contexts)
        else:
            base = _family_image(agent_recipe, agent_contexts, {
                "repo": "repo",
                "policy": "generated/agent",
            }, package_context)
    if AGENT in HARNESSES:
        agent_image = base
        if agent_lease:
            agent_image = image("Dockerfile", context = FRONTIER_GPU, contexts = {"agent-base": base})
            runner = agent_runner_image(base) if agent_runner_image else base
            gpu_roles = [_runner(GPU_RUNNER_ROLE, runner, AGENT_USER, agent_lease["machine"], assets = agent_lease.get("assets", []))]
            gpu_grants = [_session(GPU_GRANT, GPU_RUNNER_ROLE, agent_lease, "Use frontier-gpu to run your benchmarks on a leased GPU.")]
        agent_role = _harness(agent_image, agent, gpu, agent_model_routes, model_budgets.get("agent"), agent_env)
    elif AGENT == "reference":
        driver = reference_image() if reference_image else images["train"]
        agent_role = _reference(driver, reference_patch, noop_patch_file, deadline_seconds)
    else:
        fail("`--arg agent` is `{}`: give one of {}".format(AGENT, ", ".join(sorted(HARNESSES.keys()) + ["reference"])))
    judge_modes = [("train_judge", "train"), ("final_judge", "eval")]
    moved_seconds = _moved_seconds(judge, submission_max_bytes)
    runners = [
        _runner(
            role + "_" + name,
            lease.get("image") or (images[mode] if lease["trusted"] else base),
            VERIFIER_USER if lease["trusted"] else AGENT_USER,
            lease["machine"],
            lease.get("assets", []),
            lease.get("pod", {}).get(mode, {}),
        )
        for role, mode in judge_modes
        for name, lease in judge_leases.items()
        if mode in lease["instance_seconds"]
    ]
    judges = [
        _verifier(
            role,
            images[mode],
            mode,
            datasets[mode],
            judge,
            [
                _session(
                    name,
                    role + "_" + name,
                    lease | {"instance_seconds": lease["instance_seconds"][mode]},
                    "Run this verification step on its declared machine.",
                )
                for name, lease in judge_leases.items()
                if mode in lease["instance_seconds"]
            ],
            judge_model_routes,
            model_budgets.get(role),
            judge_env,
            judge_assets.get(mode, []),
        )
        for role, mode in judge_modes
    ]
    grants = [
        {"name": "train", "help": TRAIN_HELP, "job": {
            "target": "train_judge",
            "body": train_call,
            "keywords": {"metrics": visible_metrics.keys() + VERIFIER_METRICS},
            "payload_max_bytes": submission_max_bytes,
            "calls": train_calls,
            "cumulative_seconds": train_cumulative_seconds,
            "call_timeout_seconds": _seconds(
                "train_call_timeout_seconds",
                TRAIN_TIMEOUT,
                judge_timeout_seconds + moved_seconds,
            ),
        }},
    ] + gpu_grants + [
        {"name": "final", "help": FINAL_HELP, "output": "submit"},
    ]
    agent_role = agent_role | {"runtime": {"agent": agent_role["runtime"]["agent"] | {"grants": grants}}}
    workflow(
        deadline_seconds = deadline_seconds,
        name = "frontier-cs/" + package_name().split("/")[-1],
        roles = [agent_role] + judges + gpu_roles + runners,
        final = {
            "target": "final_judge",
            "body": final_call,
            "payload_max_bytes": submission_max_bytes,
            "timeout_seconds": (final_timeout_seconds or judge_timeout_seconds) + moved_seconds,
        },
    )
