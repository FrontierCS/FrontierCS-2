"""Pi, Earendil's coding agent (`@earendil-works/pi-coding-agent`), as an agent's harness: `pi`
adds Pi 1.10.0 to an agent's image and writes the runtime of one `pi --print`, with the route to its
model.

Pi works in its workspace, and keeps its home (`HOME`), with its configuration and its sessions in
`.pi/agent`, and its temporary files (`TMPDIR`) in a directory of its own there. It writes its last
message to its standard output and an error to its standard error. It reaches the model only at
the endpoint `sandboxd` serves, `MODEL_URL`, on the Chat Completions API, through the one provider
its model file names, with a stand-in key: the host holds the key, and the route passes no
client's.
"""

load("//lib/harness/node/node.star", "NODE", "node")

# Where `layer/Dockerfile` installs Pi.
_ROOT = "/harness/pi-1.10.0"

# The thinking levels the model file offers, each sent as the request's `reasoning_effort`.
_EFFORTS = ["low", "medium", "high"]

_PROVIDER = "pumpkin"

def pi(
        base,
        *,
        model,
        effort,
        workspace,
        prompt,
        finalize_grace_seconds,
        max_output_tokens,
        context_tokens):
    """An agent role's `image` and `runtime`, for Pi on `model` at `effort`.

    Pi runs once, as `pi --print`, unattended, with its files readable by the agent's user alone.

    Args:
      base: agent image. The layer adds Node.
      model: model name to request through the route.
      effort: value from `_EFFORTS` for the request's `reasoning_effort`.
      workspace: absolute working directory that holds the harness's home.
      prompt: nonempty task description that does not begin with `@`.
      finalize_grace_seconds: how long the agent may run after a call ends its work.
      max_output_tokens: positive token limit for each answer (`max_completion_tokens`).
      context_tokens: size of the model's context window in tokens.

    Returns:
      A dict of `image`, `base` with Pi added; and `runtime`, the agent's runtime that runs it,
      with its `egress`, the route to `model`, on the Chat Completions API, with the header Pi
      sends that describes its client.
    """
    if effort not in _EFFORTS:
        fail("`{}` is not a thinking level of Pi's: use one of {}".format(effort, ", ".join(_EFFORTS)))
    if prompt == None or prompt == "":
        fail("Pi runs only on a prompt: give a string that is not empty")

    # Pi reads an argument that begins with `@` as a file to attach, even after `--`.
    if prompt.startswith("@"):
        fail("Pi reads a prompt that begins with `@` as a file's path: begin it with another character")
    if context_tokens < 1:
        fail("`{}` is not a number of tokens: give a positive int".format(context_tokens))
    if max_output_tokens < 1:
        fail("`{}` is not a number of tokens: give a positive int".format(max_output_tokens))

    # A normalized absolute path ends in `/` only if it is `/`. The home is not `.pi`, where Pi
    # looks for a project's own configuration. Pi keeps its configuration and its sessions in
    # `.pi/agent` below its home.
    home = ("" if workspace == "/" else workspace) + "/.pi-home"
    tmp = home + "/tmp"
    agent = home + "/.pi/agent"
    models = {"providers": {_PROVIDER: {
        # Pi sends its requests to `<base URL>/chat/completions`.
        "baseUrl": MODEL_URL + "/v1",
        "api": "openai-completions",
        # Pi sends it as its bearer key; the route passes no `authorization` upstream.
        "apiKey": "pumpkin",
        "models": [{
            "id": model,
            "reasoning": True,
            "thinkingLevelMap": {level: level for level in _EFFORTS},
            "contextWindow": context_tokens,
            "maxTokens": max_output_tokens,
            # The request's form, which Pi would otherwise guess from the endpoint's URL: no
            # `store` and the instructions as a `system` message, which every Chat Completions
            # upstream takes.
            "compat": {
                "supportsStore": False,
                "supportsDeveloperRole": False,
                "supportsReasoningEffort": True,
                "thinkingFormat": "openai",
                "maxTokensField": "max_completion_tokens",
            },
        }],
    }}}
    settings = {
        # An hour without a byte of the model's stream before Pi gives up on a request, so that a
        # model that thinks long at a high effort is waited for.
        "httpIdleTimeoutMs": 3600000,
        "retry": {"maxRetries": 16},
    }
    return {
        "image": image(
            "Dockerfile",
            context = "//lib/harness/pi/layer",
            contexts = {"base": base, "node": node()},
        ),
        "runtime": {"agent": {
            "command": {
                # Pi on `node`, started directly (`node.star` says why). `--print` runs one turn on
                # the prompt, which follows `--` so that it may begin with `-`, and writes only its
                # last message to its standard output, or an error to its standard error and exits
                # nonzero
                # (https://github.com/earendil-works/pi/blob/23b38e60d3506a7fefc2b31db65e680f4d7a8350/packages/coding-agent/docs/cli-integration.md?plain=1#L22-L30).
                # It reads no project's own configuration (`--no-approve`), fetches nothing but the
                # model's answers (`--offline`), and loads no extension, MCP server, prompt
                # template, theme or skill. Its tools are those it starts with but `grep` and
                # `find`, which would download their programs.
                "argv": [
                    NODE,
                    _ROOT + "/node_modules/@earendil-works/pi-coding-agent/dist/bundle/cli.js",
                    "--print",
                    "--offline",
                    "--no-approve",
                    "--provider",
                    _PROVIDER,
                    "--model",
                    model,
                    "--thinking",
                    effort,
                    "--tools",
                    "read,bash,edit,write",
                    "--no-extensions",
                    "--no-mcp",
                    "--no-prompt-templates",
                    "--no-themes",
                    "--no-skills",
                    "--",
                    prompt,
                ],
                "env": ["HOME=" + home, "TMPDIR=" + tmp],
                "cwd": workspace,
            },
            "dirs": [{"path": path, "mode": "0700"} for path in [home, tmp, home + "/.pi", agent]],
            "files": [
                {"path": agent + "/models.json", "mode": "0600", "content": json.encode(models)},
                {"path": agent + "/settings.json", "mode": "0600", "content": json.encode(settings)},
            ],
            "finalize_grace_seconds": finalize_grace_seconds,
            "egress": {"model": [{
                "api": "chat",
                "models": [model],
                "request_headers": ["user-agent"],
            }]},
        }},
    }
