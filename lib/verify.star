"""The train and final bodies, which each run the shared verifier once on the payload."""

# Must match the target environment's `FRONTIER_PAYLOAD_PATH`.
PAYLOAD = "/pumpkin/in/payload/raw"

VERIFIER = ["/opt/frontier/verifier"]

# `FRONTIER_RESULT_PATH`, `/frontier/output/result.json`, seen through the link `/frontier/output`.
RESULT = "/pumpkin/out/result.json"

def _verified(target, payload):
    target.put(PAYLOAD, payload)
    target.run(VERIFIER)
    return json.decode(target.get(RESULT))

def train_call(target: Target, payload: Payload, *, metrics: list[str]):
    """A train call: the part of the result the agent sees.

    Args:
      target: the train judge's sandbox.
      payload: the agent's train submission.
      metrics: the result's `metrics` the agent sees.

    Returns:
      The result's `raw_score`, `metrics` and `failure`, each where present.
    """
    result = _verified(target, payload)
    found = result.get("metrics", {})
    raw = {"raw_score": result["raw_score"]} if "raw_score" in result else {}
    shown = {name: found[name] for name in metrics if name in found}
    failure = {"failure": result["failure"]} if "failure" in result else {}
    return raw | shown | failure

def final_call(target: Target, submissions):
    """The final call.

    Args:
      target: the final judge's sandbox.
      submissions: the last saved payload by agent role name.

    Returns:
      The whole result, since no agent sees it, with `raw_score` as `score`. `status` is left
      out when `passed`, which would read as a verdict beside a score.
    """
    payload = submissions["agent"]
    if payload == None:
        return {"score": 0.0, "beats_reference": 0, "summary": "the agent submitted nothing"}
    result = _verified(target, payload)
    private = result.get("private_metrics", {})
    shown = {"score": result["raw_score"]} if "raw_score" in result else {}
    status = {"status": result["status"]} if result.get("status", "passed") != "passed" else {}
    beats = {"beats_reference": private["beats_reference"]} if "beats_reference" in private else {}
    names = ["summary", "metrics", "private_metrics", "failure"]
    rest = {name: result[name] for name in names if name in result}
    return shown | status | beats | rest
