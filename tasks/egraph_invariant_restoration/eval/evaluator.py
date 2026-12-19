"""Paired, judge-clock evaluator for the excised egg rebuilding pipeline.

evaluate(tree) on the shared verifier: `tree` is pristine/ with only the editable files overlaid.
check_tree refuses the content rules that keep the measurement honest (content_policy). The
reference is pristine/ + reference.patch. Every build and every test process of candidate and
reference runs under the shared isolate launcher (isolate.run: no judge files, clean environment,
no network, private disk): a build instance returns the three test binaries, a guard instance
runs one guard, and each timed sample is one instance whose judge-written driver repeats the
workload process and times each invocation with the judge's wall clock, as before. Both pass
six invariant guards and simple_tests, then are timed in nine paired samples per workload
(after one warm-up).

Score: G_C = geomean over the active workloads of the candidate's median wall-clock seconds;
raw_score = score_unbounded = 100 * S / (S + G_C) with the fixed anchor S = 0.020 s.
Any build, guard, correctness, deadline or sandbox failure is a scored zero.

Metrics (one beat_spec_workload_passes row per workload; development: 3, final: 6):
  wall_clock_seconds  median process wall clock; lower; passes if C <= 0.95 * R
  congruence_seconds  median apply+rebuild seconds from the Runner report; lower;
                      passes if C <= 0.95 * R
beats_reference = 1 iff every workload passes the guards and both metrics.
The metric definitions before the task.toml migration are kept in the authoring records.
"""
from __future__ import annotations

import difflib, json, math, os, random, re, shutil, statistics, subprocess, sys, tempfile, time
from pathlib import Path
from types import SimpleNamespace
TASK_DIR = Path(__file__).resolve().parent
if str(TASK_DIR) not in sys.path:
    sys.path.insert(0, str(TASK_DIR))
import isolate  # the shared launcher, beside edit_scope in the Verifier base

AUTHENTIC_ENTRYPOINT = "tests/simple.rs"
PRISTINE = TASK_DIR / "pristine"

REPETITIONS, WARMUPS = 9, 1
BUILD_TIMEOUT, RUN_TIMEOUT, EVALUATION_DEADLINE_SECONDS = 240, 30, 1700
MIN_SAMPLE_SECONDS, MIN_SAMPLE_RUNS = 4.0, 3
MATERIAL_SPEEDUP_RATIO = 0.95
DEV = [("dev_ematching", "math", "math_ematching_bench", {"EGG_ITER_LIMIT": "6", "EGG_SAMPLES": "20"}),
       ("dev_diff_explanations", "math", "diff_power_harder", {}),
       ("dev_associative", "math", "math_associate_adds", {})]
FINAL = [("final_integration", "math", "integ_part2", {}),
         ("final_radical", "math", "math_simplify_root", {}),
         ("final_factorization", "math", "math_simplify_factor", {})]

TARGETS = ("simple", "math", "frontier_correctness")
# The Rust toolchain lives under /usr/local (readable in every instance); cargo stays offline on
# the vendored dependencies and writes only inside the instance.
PATH = "/usr/local/cargo/bin:/usr/local/bin:/usr/bin:/bin"
ENV = {"CARGO_NET_OFFLINE": "true", "CARGO_BUILD_JOBS": "8",
       "CARGO_HOME": "/usr/local/cargo", "RUSTUP_HOME": "/usr/local/rustup",
       "CARGO_TARGET_DIR": "{work}/target", "RUST_TEST_THREADS": "1",
       "RAYON_NUM_THREADS": "1", "RUSTUP_TOOLCHAIN": "1.94.1-x86_64-unknown-linux-gnu"}
# Build instance: compile, then hand back the uniquely identified test binaries.
BUILD_SCRIPT = r'''
cargo test --release --locked --offline --no-run --test simple --test math --test frontier_correctness >&2 || exit 3
for target in simple math frontier_correctness; do
  found=""; count=0
  for path in target/release/deps/"$target"-*; do
    if [ -f "$path" ] && [ -x "$path" ]; then found=$path; count=$((count + 1)); fi
  done
  [ "$count" = 1 ] || exit 4
  cp "$found" "$1/$target" || exit 5
done
'''
# Sample driver (judge code, runs inside the instance): repeats the workload process until at
# least min_runs have run and min_seconds of invocation time have elapsed, timing each invocation
# with perf_counter around the whole process; prints one JSON object. After each invocation it
# checks that nothing was left for the next one: nothing in the instance's writable directories
# (work, out, home, tmp, each directory itself and everything below) changed in name, kind, mode,
# size, modification or change time or inode, or became unreadable, and no process outlived the
# invocation (an orphan is a child of the launcher, which is the driver's parent), so the
# measurement rules hold whatever the submitted code can call. A new instance for each invocation
# would need no check, but costs about 0.15 s each against invocations of about 15 ms, and a
# sample of at least 4 s would take minutes: the evaluation would not fit its deadline.
DRIVER = r"""
import json, os, subprocess, sys, time
spec = json.loads(sys.argv[1])
command = [spec["binary"], *spec["args"]]
roots = [os.getcwd(), spec["out"], os.environ["TMPDIR"], os.environ["HOME"]]

def fail(error):
    raise OSError(error)

def entry(path):
    info = os.lstat(path)
    return (path, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_ino)

def state():
    files, strays = [], []
    for root in roots:
        files.append(entry(root))
        for directory, names, others in os.walk(root, onerror=fail):
            files.extend(entry(os.path.join(directory, name)) for name in names + others)
    for pid in os.listdir("/proc"):
        if pid.isdigit() and int(pid) != os.getpid():
            try:
                with open("/proc/" + pid + "/stat") as stat:
                    if int(stat.read().rsplit(")", 1)[1].split()[1]) == os.getppid():
                        strays.append(pid)
            except OSError:
                pass
    return sorted(files), strays

before = state()
runs, total = [], 0.0
while len(runs) < spec["min_runs"] or total < spec["min_seconds"]:
    started = time.perf_counter()
    try:
        proc = subprocess.run(command, text=True, capture_output=True, timeout=spec["timeout"])
    except subprocess.TimeoutExpired:
        print(json.dumps({"error": "timeout"}))
        raise SystemExit(0)
    total += time.perf_counter() - started
    runs.append({"returncode": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr})
    if proc.returncode:
        break
    try:
        unchanged = state() == before
    except OSError:
        unchanged = False
    if not unchanged:
        print(json.dumps({"error": "state"}))
        raise SystemExit(0)
print(json.dumps({"elapsed": total / len(runs), "count": len(runs), "runs": runs}))
"""

GUARD_SOURCE = r'''use egg::*;
define_language! { enum GuardLang { Symbol(Symbol), "f" = F(Id), "+" = Add([Id; 2]), Num(i32), } }

#[derive(Default)]
struct Reachability;
impl Analysis<GuardLang> for Reachability {
    type Data = u64;
    fn make(egraph: &mut EGraph<GuardLang, Self>, node: &GuardLang, _id: Id) -> u64 {
        match node {
            GuardLang::Num(n) => 1u64 << (*n as u32),
            GuardLang::Symbol(_) => 0,
            _ => node.fold(0, |bits, child| bits | egraph[child].data),
        }
    }
    fn merge(&mut self, to: &mut u64, from: u64) -> DidMerge {
        let before = *to;
        *to |= from;
        DidMerge(*to != before, from != *to)
    }
}

#[test]
fn frontier_invariants_and_extraction() {
    let mut g: EGraph<GuardLang, ()> = EGraph::default();
    let a = g.add(GuardLang::Symbol("a".into()));
    let b = g.add(GuardLang::Symbol("b".into()));
    let fa = g.add(GuardLang::F(a)); let fb = g.add(GuardLang::F(b));
    g.union(a, b); g.rebuild();
    assert!(g.clean); assert_eq!(g.find(fa), g.find(fb));
    assert_eq!(g.add(GuardLang::F(a)), g.find(fa));
    for class in g.classes() {
        assert_eq!(class.id, g.find(class.id));
        for node in &class.nodes { for child in node.children() { assert_eq!(*child, g.find(*child)); } }
    }
    let expr: RecExpr<GuardLang> = "(+ 0 (+ 0 x))".parse().unwrap();
    let rules: Vec<Rewrite<GuardLang, ()>> = vec![rewrite!("zero"; "(+ 0 ?x)" => "?x")];
    let runner = Runner::default().with_expr(&expr).run(&rules);
    let (_, best) = Extractor::new(&runner.egraph, AstSize).find_best(runner.roots[0]);
    assert_eq!(best.to_string(), "x");
}

#[test]
fn frontier_analysis_propagation() {
    let mut g: EGraph<GuardLang, Reachability> = EGraph::default();
    let a = g.add(GuardLang::Num(0));
    let b = g.add(GuardLang::Num(1));
    let fa = g.add(GuardLang::F(a));
    let sum = g.add(GuardLang::Add([fa, b]));
    g.union(a, b);
    g.rebuild();
    assert_eq!(g[a].data, 0b11);
    assert_eq!(g[fa].data, 0b11);
    assert_eq!(g[sum].data, 0b11);
}

#[test]
fn frontier_explanations() {
    let start: RecExpr<GuardLang> = "a".parse().unwrap();
    let end: RecExpr<GuardLang> = "b".parse().unwrap();
    let rules: Vec<Rewrite<GuardLang, ()>> = vec![rewrite!("a-to-b"; "a" => "b")];
    let mut runner = Runner::default().with_explanations_enabled().with_expr(&start).run(&rules);
    let proof = runner.explain_equivalence(&start, &end).get_flat_strings();
    assert!(!proof.is_empty());
}

// The guards below check rebuild against a naive congruence closure, through the public API.
fn frontier_rng(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

// Each class holds the set of `nK` leaves below it, so a merge must reach every ancestor.
#[derive(Default)]
struct LeafBits;
fn leaf_bits(node: &SymbolLang, data: impl Fn(Id) -> u64) -> u64 {
    let own = match node.op.as_str().strip_prefix('n') {
        Some(k) if node.children.is_empty() => 1u64 << k.parse::<u32>().unwrap(),
        _ => 0,
    };
    node.children.iter().fold(own, |bits, child| bits | data(*child))
}
impl Analysis<SymbolLang> for LeafBits {
    type Data = u64;
    fn make(egraph: &mut EGraph<SymbolLang, Self>, node: &SymbolLang, _id: Id) -> u64 {
        leaf_bits(node, |child| egraph[child].data)
    }
    fn merge(&mut self, to: &mut u64, from: u64) -> DidMerge {
        let before = *to;
        *to |= from;
        DidMerge(*to != before, from != *to)
    }
}

trait FrontierAnalysis: Analysis<SymbolLang> + Default + 'static {
    fn check_data(_g: &EGraph<SymbolLang, Self>) {}
}
impl FrontierAnalysis for () {}
impl FrontierAnalysis for LeafBits {
    fn check_data(g: &EGraph<SymbolLang, Self>) {
        for class in g.classes() {
            let made = class.nodes.iter().fold(0, |bits, node| bits | leaf_bits(node, |id| g[id].data));
            assert_eq!(class.data, made, "analysis data of {} is not at its fixpoint", class.id);
        }
    }
}

// After rebuild: clean; canonical class and child IDs; no e-node in two classes; lookup finds each
// e-node in its own class; analysis data at its fixpoint.
fn frontier_check_invariants<N: FrontierAnalysis>(g: &EGraph<SymbolLang, N>) {
    assert!(g.clean, "rebuild left the e-graph unclean");
    let mut owner: std::collections::HashMap<&SymbolLang, Id> = Default::default();
    for class in g.classes() {
        assert_eq!(class.id, g.find(class.id), "non-canonical e-class id");
        for node in &class.nodes {
            assert!(node.all(|child| child == g.find(child)), "non-canonical child in {:?}", node);
            let other = *owner.entry(node).or_insert(class.id);
            assert_eq!(other, class.id, "congruent e-nodes in two e-classes: {:?}", node);
            assert_eq!(g.lookup(node.clone()), Some(class.id), "lookup disagrees for {:?}", node);
        }
    }
    N::check_data(g);
}

// Hash-consed terms over the e-graph: term t has e-class ids[t] (an uncanonical id with
// explanations, so proofs can name it).
struct FrontierTerms { nodes: Vec<SymbolLang>, ids: Vec<Id>, text: Vec<String> }

impl FrontierTerms {
    fn new() -> Self { FrontierTerms { nodes: vec![], ids: vec![], text: vec![] } }

    fn add<N: Analysis<SymbolLang>>(&mut self, g: &mut EGraph<SymbolLang, N>, op: &str, children: &[usize]) -> usize {
        let node = SymbolLang::new(op, children.iter().map(|&c| Id::from(c)).collect());
        if let Some(t) = self.nodes.iter().position(|n| *n == node) { return t; }
        let enode = SymbolLang::new(op, children.iter().map(|&c| self.ids[c]).collect());
        let id = if g.are_explanations_enabled() { g.add_uncanonical(enode) } else { g.add(enode) };
        let text = if children.is_empty() { op.to_string() } else {
            let args: Vec<&str> = children.iter().map(|&c| self.text[c].as_str()).collect();
            format!("({} {})", op, args.join(" "))
        };
        self.nodes.push(node);
        self.ids.push(id);
        self.text.push(text);
        self.nodes.len() - 1
    }

    // The congruence closure of `unions` over these terms, as a root term for each term.
    fn closure(&self, unions: &[(usize, usize)]) -> Vec<usize> {
        fn find(parent: &mut [usize], mut x: usize) -> usize {
            while parent[x] != x { parent[x] = parent[parent[x]]; x = parent[x]; }
            x
        }
        let mut parent: Vec<usize> = (0..self.nodes.len()).collect();
        for &(a, b) in unions {
            let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
            parent[ra] = rb;
        }
        loop {
            let mut changed = false;
            let mut seen: std::collections::HashMap<(Symbol, Vec<usize>), usize> = Default::default();
            for t in 0..self.nodes.len() {
                let children = self.nodes[t].children.iter().map(|&c| find(&mut parent, usize::from(c))).collect();
                let u = *seen.entry((self.nodes[t].op, children)).or_insert(t);
                let (rt, ru) = (find(&mut parent, t), find(&mut parent, u));
                if rt != ru { parent[rt] = ru; changed = true; }
            }
            if !changed { break; }
        }
        (0..self.nodes.len()).map(|t| find(&mut parent, t)).collect()
    }

    // The e-graph's classes are exactly the congruence closure's.
    fn check_classes<N: Analysis<SymbolLang>>(&self, g: &EGraph<SymbolLang, N>, unions: &[(usize, usize)]) {
        let roots = self.closure(unions);
        let mut class_of: std::collections::HashMap<usize, Id> = Default::default();
        let mut root_of: std::collections::HashMap<Id, usize> = Default::default();
        for t in 0..self.nodes.len() {
            let class = g.find(self.ids[t]);
            assert_eq!(*class_of.entry(roots[t]).or_insert(class), class,
                       "a congruence was missed: {} is not with its congruent terms", self.text[t]);
            assert_eq!(*root_of.entry(class).or_insert(roots[t]), roots[t],
                       "{} was merged without a union or congruence requiring it", self.text[t]);
        }
        assert_eq!(g.number_of_classes(), root_of.len(), "e-classes that hold no term");
    }
}

fn frontier_egraph<N: FrontierAnalysis>(explain: bool) -> EGraph<SymbolLang, N> {
    if explain { EGraph::default().with_explanations_enabled() } else { EGraph::default() }
}

// Six levels of f, with binary g and ternary h above each, over leaves a and b, and a cycle
// f(c) = c: one union at the bottom must merge every level in one rebuild.
fn frontier_chain<N: FrontierAnalysis>(explain: bool) {
    let mut g = frontier_egraph::<N>(explain);
    let mut terms = FrontierTerms::new();
    let (a, b, c) = (terms.add(&mut g, "n0", &[]), terms.add(&mut g, "n1", &[]), terms.add(&mut g, "n2", &[]));
    let (mut x, mut y) = (a, b);
    let mut tops = vec![];
    for _ in 0..6 {
        x = terms.add(&mut g, "f", &[x]);
        y = terms.add(&mut g, "f", &[y]);
        let (gx, gy) = (terms.add(&mut g, "g", &[x, c]), terms.add(&mut g, "g", &[y, c]));
        tops.push((terms.add(&mut g, "h", &[gx, x, a]), terms.add(&mut g, "h", &[gy, y, b])));
    }
    terms.add(&mut g, "k", &[]);
    g.rebuild();
    terms.check_classes(&g, &[]);
    let fc = terms.add(&mut g, "f", &[c]);
    let unions = [(a, b), (fc, c)];
    for &(l, r) in &unions { g.union(terms.ids[l], terms.ids[r]); }
    g.rebuild();
    frontier_check_invariants(&g);
    terms.check_classes(&g, &unions);
    let (l, r) = tops[5];
    assert_eq!(g.find(terms.ids[l]), g.find(terms.ids[r]));
}

#[test]
fn frontier_chained_congruence() {
    for explain in [false, true] {
        frontier_chain::<()>(explain);
        frontier_chain::<LeafBits>(explain);
    }
}

// Random terms over nullary, unary, binary, ternary and variadic operators, merged by growing
// batches of unions (cycles included) with terms added between rebuilds. With explanations,
// proofs between equal terms must start and end at those terms and check against the unions.
fn frontier_random<N: FrontierAnalysis>(seed: u64, explain: bool) {
    let mut state = seed;
    let mut g = frontier_egraph::<N>(explain);
    let mut terms = FrontierTerms::new();
    let mut unions: Vec<(usize, usize)> = vec![];
    let mut rules: Vec<Rewrite<SymbolLang, N>> = vec![];
    for round in 0..8u64 {
        for _ in 0..40 {
            let n = terms.nodes.len() as u64;
            let kind = if n < 6 { 0 } else { frontier_rng(&mut state) % 6 };
            let arity = [0, 1, 1, 2, 3, frontier_rng(&mut state) % 4][kind as usize];
            let kids: Vec<usize> = (0..arity).map(|_| (frontier_rng(&mut state) % n) as usize).collect();
            let leaf = format!("n{}", frontier_rng(&mut state) % 6);
            let op = [leaf.as_str(), "f", "u", "g", "h", "list"][kind as usize];
            terms.add(&mut g, op, &kids);
        }
        for _ in 0..1 + frontier_rng(&mut state) % (3 + round) {
            let n = terms.nodes.len() as u64;
            let (x, y) = ((frontier_rng(&mut state) % n) as usize, (frontier_rng(&mut state) % n) as usize);
            unions.push((x, y));
            if explain {
                let name = format!("u{}", unions.len());
                let l: Pattern<SymbolLang> = terms.text[x].parse().unwrap();
                let r: Pattern<SymbolLang> = terms.text[y].parse().unwrap();
                g.union_instantiations(&l.ast, &r.ast, &Default::default(), name.clone());
                rules.push(Rewrite::new(name, l, r).unwrap());
            } else {
                g.union(terms.ids[x], terms.ids[y]);
            }
        }
        g.rebuild();
        frontier_check_invariants(&g);
        terms.check_classes(&g, &unions);
        if explain {
            let roots = terms.closure(&unions);
            let mut proofs = 0;
            for t in 0..terms.nodes.len() {
                for u in t + 1..terms.nodes.len() {
                    if roots[t] != roots[u] || proofs == 12 || frontier_rng(&mut state) % 4 != 0 { continue; }
                    proofs += 1;
                    let mut proof = g.explain_id_equivalence(terms.ids[t], terms.ids[u]);
                    let flat = proof.make_flat_explanation().clone();
                    assert_eq!(flat[0].remove_rewrites().to_string(), terms.text[t], "a proof starts elsewhere");
                    assert_eq!(flat[flat.len() - 1].remove_rewrites().to_string(), terms.text[u], "a proof ends elsewhere");
                    proof.check_proof(&rules);
                }
            }
        }
    }
}

#[test]
fn frontier_random_congruence() {
    for seed in 0..6 {
        for explain in [false, true] {
            frontier_random::<()>(seed, explain);
            frontier_random::<LeafBits>(seed, explain);
        }
    }
}

// Equality saturation through Runner: every iteration starts from a rebuilt e-graph whose
// invariants must hold, and the result must contain a known equal expression.
fn frontier_saturate<N: FrontierAnalysis>(explain: bool) {
    let rules: Vec<Rewrite<SymbolLang, N>> = vec![
        rewrite!("comm-g"; "(g ?a ?b)" => "(g ?b ?a)"),
        rewrite!("assoc-g"; "(g ?a (g ?b ?c))" => "(g (g ?a ?b) ?c)"),
        rewrite!("dist"; "(h ?a (g ?b ?c) ?d)" => "(g (h ?a ?b ?d) (h ?a ?c ?d))"),
        rewrite!("f-g"; "(f (g ?a ?b))" => "(g (f ?a) (f ?b))"),
        rewrite!("ff"; "(f (f ?a))" => "?a"),
    ];
    let start: RecExpr<SymbolLang> = "(h n0 (g n1 (g (f (f n2)) (g n3 n6))) (f (g n4 n5)))".parse().unwrap();
    let goal: RecExpr<SymbolLang> =
        "(g (g (h n0 n6 (f (g n4 n5))) (h n0 n1 (f (g n4 n5)))) (g (h n0 n3 (f (g n5 n4))) (h n0 n2 (g (f n4) (f n5)))))".parse().unwrap();
    let mut runner: Runner<SymbolLang, N> = Runner::default();
    if explain { runner = runner.with_explanations_enabled(); }
    let mut runner = runner
        .with_iter_limit(10).with_node_limit(50_000).with_scheduler(SimpleScheduler)
        .with_hook(|r| { frontier_check_invariants(&r.egraph); Ok(()) })
        .with_expr(&start)
        .run(&rules);
    frontier_check_invariants(&runner.egraph);
    let root = runner.egraph.find(runner.roots[0]);
    assert_eq!(runner.egraph.lookup_expr(&goal).map(|id| runner.egraph.find(id)), Some(root), "saturation lost an equality");
    if explain { runner.explain_equivalence(&start, &goal).check_proof(&rules); }
}

#[test]
fn frontier_saturation_invariants() {
    for explain in [false, true] {
        frontier_saturate::<()>(explain);
        frontier_saturate::<LeafBits>(explain);
    }
}
'''
# The fixed upstream harness (src/test.rs, src/run.rs; outside the editable surface)
# prints exactly one Runner report per workload process. Its Apply and Rebuild
# lines are Runner's own Instant measurements around applying matches and
# EGraph::rebuild, i.e. the paper's congruence-maintenance time (Section 3.4).
RUNNER_REPORT_RE = re.compile(
    # libtest prints "test <name> ... " immediately before the report on stdout,
    # so the block may start mid-line; its internal line structure is exact.
    r"(?m)Runner report\n=+\n  Stop reason: [^\n]*\n  Iterations: (\d+)\n"
    r"  Egraph size: (\d+) nodes, (\d+) classes, (\d+) memo\n  Rebuilds: (\d+)\n"
    r"  Total time: ([^\s]+)\n    Search:  \([^)\n]*\) ([^\s]+)\n"
    r"    Apply:   \([^)\n]*\) ([^\s]+)\n    Rebuild: \([^)\n]*\) ([^\s]+)$")
# Measurement rules (the sandbox makes judge files, environment and network unreachable, so the
# old verifier-access tokens are gone): `unsafe` would let solver code patch the in-process Runner
# timers; files and helper processes would let one timed invocation hand work to the next within
# a sample; process::exit could end a process after forging its test summary.
FORBIDDEN = re.compile(r"(?:unsafe\b|std\s*::\s*(?:fs|process)|std\s*::\s*\{[^;]*\b(?:fs|process)\b"
                       r"|Command\s*::|process\s*::\s*exit)", re.I)


def _remaining(deadline, wanted):
    left = deadline - time.monotonic()
    if left <= 5:
        raise TimeoutError("overall evaluation deadline reached")
    return min(wanted, max(1.0, left - 5))


def _instance(argv, deadline, wanted, env=ENV, **kwargs):
    """One sandboxed instance; an instance cut by the deadline ends the evaluation."""
    timeout = _remaining(deadline, wanted)
    result = isolate.run(argv, timeout_seconds=timeout, env=env, path=PATH, **kwargs)
    if result.timed_out:
        raise TimeoutError("sandboxed instance exceeded its time limit")
    return result


def _validate_source(tree):
    base = PRISTINE
    for rel in ("src/egraph.rs", "src/tutorials/_01_background.rs", "src/tutorials/mod.rs"):
        delta = difflib.ndiff((base / rel).read_text(errors="replace").splitlines(),
                             (tree / rel).read_text(errors="replace").splitlines())
        additions = "\n".join(x[2:] for x in delta if x.startswith("+ "))
        if FORBIDDEN.search(additions):
            raise ValueError("editable source uses forbidden verifier-access capability")
    ext = tree / "src" / "solver_extensions"
    if ext.exists():
        for path in ext.rglob("*.rs"):
            if FORBIDDEN.search(path.read_text(errors="replace")):
                raise ValueError("solver extension uses forbidden verifier-access capability")


def _require_one_test(proc, name):
    summary = re.search(r"test result: ok\. 1 passed; 0 failed; 0 ignored; 0 measured; "
                        r"\d+ filtered out; finished in [0-9.]+s", proc.stdout)
    named = (f"test {name} ... " in proc.stdout and
             (re.search(rf"(?m)^test {re.escape(name)} \.\.\. ok$", proc.stdout)
              or re.search(r"(?m)^ok$", proc.stdout)))
    if proc.returncode or not summary or not named or "running 1 test" not in proc.stdout:
        raise ValueError("workload did not execute exactly one expected test")


def _invoke(binaries, workload, deadline, min_runs=1, min_seconds=0.0):
    """Run one workload process (or a sample of them) in one instance; returns (elapsed, procs)."""
    _, target, name, *rest = workload
    extra = rest[0] if rest else {}
    spec = {"binary": "{work}/" + target, "min_runs": min_runs, "min_seconds": min_seconds,
            "args": ["--exact", name, "--nocapture", "--test-threads=1"],
            "timeout": _remaining(deadline, RUN_TIMEOUT), "out": "{out}"}
    argv = [sys.executable, "-I", "-S", "-c", DRIVER, json.dumps(spec)]
    result = _instance(argv, deadline, EVALUATION_DEADLINE_SECONDS, tree=binaries[target],
                       env={**ENV, **extra}, output_bytes=256 << 20)
    if result.returncode or result.limit:
        raise ValueError("workload driver failed")
    report = json.loads(result.stdout)
    if report.get("error") == "state":
        raise ValueError("workload process left files or processes behind")
    if "error" in report:
        raise TimeoutError("workload process exceeded its time limit")
    procs = [SimpleNamespace(**run) for run in report["runs"]]
    return report["elapsed"], procs


def _prepare_tree(tree, deadline):
    _validate_source(tree)
    (tree / "tests" / "frontier_correctness.rs").write_text(GUARD_SOURCE)
    build = _instance(["sh", "-c", BUILD_SCRIPT, "build", "{out}"], deadline, BUILD_TIMEOUT,
                      tree=tree, outputs=TARGETS, output_bytes=1 << 30)
    if build.returncode == 4: raise ValueError("could not identify a test binary")
    if build.returncode or build.limit: raise ValueError("release build failed")
    binaries = {}
    for target in TARGETS:
        data = build.outputs.get(target)
        if not data: raise ValueError(f"could not identify {target} test binary")
        # Each binary in a directory of its own: the instance copies only that one.
        directory = tree.parent / "bin" / target
        directory.mkdir(parents=True)
        (directory / target).write_bytes(data)
        (directory / target).chmod(0o755)
        binaries[target] = directory
    for name in ("frontier_invariants_and_extraction", "frontier_analysis_propagation",
                 "frontier_explanations", "frontier_chained_congruence",
                 "frontier_random_congruence", "frontier_saturation_invariants"):
        guard = ("guard", "frontier_correctness", name)
        _, procs = _invoke(binaries, guard, deadline)
        _require_one_test(procs[0], name)
    upstream = ("upstream", "simple", "simple_tests")
    _, procs = _invoke(binaries, upstream, deadline)
    _require_one_test(procs[0], upstream[2])
    return binaries


def _runner_report(proc):
    """Parse the single trusted Runner report of one workload process.

    A second report (for example text printed by solver code) or a malformed
    one rejects the invocation instead of being averaged.
    """
    text = proc.stdout + "\n" + proc.stderr
    if text.count("Runner report") != 1:
        raise ValueError("workload did not print exactly one Runner report")
    match = RUNNER_REPORT_RE.search(text)
    if not match:
        raise ValueError("malformed Runner report")
    search, apply_, rebuild = (float(match.group(i)) for i in (7, 8, 9))
    if not all(math.isfinite(v) and v >= 0 for v in (search, apply_, rebuild)):
        raise ValueError("malformed Runner report timing")
    return {"apply_seconds": apply_, "rebuild_seconds": rebuild,
            "congruence_seconds": apply_ + rebuild,
            "iterations": int(match.group(1)), "runner_rebuilds": int(match.group(5))}


def _sample(binaries, workload, deadline):
    elapsed, outputs = _invoke(binaries, workload, deadline, MIN_SAMPLE_RUNS, MIN_SAMPLE_SECONDS)
    for proc in outputs:
        _require_one_test(proc, workload[2])
    count = len(outputs)
    reports = [_runner_report(proc) for proc in outputs]
    congruence = math.fsum(r["congruence_seconds"] for r in reports) / count
    return elapsed, count, congruence, reports[-1]


def _measure(candidate, reference, suite, deadline):
    out_c, out_r, raw, cong_c, cong_r = {}, {}, {}, {}, {}
    rng = random.Random(0xE66)
    for workload in suite:
        key = workload[0]
        for _ in range(WARMUPS):
            _sample(candidate, workload, deadline)
            _sample(reference, workload, deadline)
        cv, rv, ccv, rcv, pairs = [], [], [], [], []
        for ref_first in [bool(rng.getrandbits(1)) for _ in range(REPETITIONS)]:
            if ref_first:
                r, rn, rc, rrep = _sample(reference, workload, deadline)
                c, cn, cc, crep = _sample(candidate, workload, deadline)
            else:
                c, cn, cc, crep = _sample(candidate, workload, deadline)
                r, rn, rc, rrep = _sample(reference, workload, deadline)
            cv.append(c); rv.append(r); ccv.append(cc); rcv.append(rc)
            pairs.append({"candidate_seconds": c, "reference_seconds": r,
                          "candidate_runs": cn, "reference_runs": rn,
                          "candidate_congruence_seconds": cc,
                          "reference_congruence_seconds": rc,
                          # Diagnostics only: Runner's last-invocation report.
                          # "runner_rebuilds" sums values returned by the
                          # candidate's own EGraph::rebuild and is not a
                          # trusted repair-call count.
                          "candidate_last_report": crep,
                          "reference_last_report": rrep})
        out_c[key], out_r[key], raw[key] = statistics.median(cv), statistics.median(rv), pairs
        cong_c[key], cong_r[key] = statistics.median(ccv), statistics.median(rcv)
        if not (cong_c[key] > 0 and cong_r[key] > 0):
            raise ValueError("congruence-maintenance time was not measured")
    return out_c, out_r, raw, cong_c, cong_r


def _score_timings(candidate_times, reference_times, suite, final=False,
                   candidate_congruence=None, reference_congruence=None):
    scale_seconds = 0.020
    candidate_objective = math.exp(statistics.mean(
        math.log(candidate_times[k]) for k, *_ in suite))
    reference_objective = math.exp(statistics.mean(
        math.log(reference_times[k]) for k, *_ in suite))
    score = 100.0 * scale_seconds / (scale_seconds + candidate_objective)
    reference_score = 100.0 * scale_seconds / (scale_seconds + reference_objective)
    if candidate_congruence is None or reference_congruence is None:
        raise ValueError("congruence-maintenance measurements are required")
    rows = [{"workload": f"workload_{i + 1}",
             "metrics": {"wall_clock_seconds":
                         candidate_times[k] <= MATERIAL_SPEEDUP_RATIO * reference_times[k],
                         "congruence_seconds":
                         candidate_congruence[k]
                         <= MATERIAL_SPEEDUP_RATIO * reference_congruence[k]}}
            for i, (k, *_rest) in enumerate(suite)]
    metrics = {"beat_spec_workload_passes": rows,
               "beats_reference": int(all(value for r in rows for value in r["metrics"].values())),
               "reference_score": reference_score,
               "margin": score - reference_score}
    if not final:
        metrics["candidate_dev_wall_clock_seconds_median"] = statistics.median(candidate_times.values())
        metrics["candidate_dev_congruence_seconds_median"] = statistics.median(
            candidate_congruence[k] for k, *_ in suite)
    return score, score, metrics


class _Tree:
    """A disposable judge-side copy (plus its built binaries) in its own directory."""

    def __init__(self, source):
        self.parent = Path(tempfile.mkdtemp(prefix="egraph-"))
        self.workdir = self.parent / "tree"
        shutil.copytree(source, self.workdir, symlinks=True)
        for directory, _names, files in os.walk(self.workdir):
            for name in [directory, *(os.path.join(directory, f) for f in files)]:
                if not os.path.islink(name):
                    os.chmod(name, os.stat(name).st_mode | 0o200)

    def dispose(self):
        shutil.rmtree(self.parent, ignore_errors=True)


def _reference_tree():
    tree = _Tree(PRISTINE)
    proc = subprocess.run(["git", "apply", "--whitespace=nowarn", str(TASK_DIR / "reference.patch")],
                          cwd=tree.workdir, capture_output=True, text=True, timeout=300,
                          env={**os.environ, "GIT_CEILING_DIRECTORIES": str(tree.parent)})
    if proc.returncode:
        tree.dispose()
        raise RuntimeError("reference unavailable")
    return tree


def check_tree(tree, pristine, changes):
    """Shared-verifier hook: the edited sources use no forbidden verifier-access capability."""
    try:
        _validate_source(Path(tree))
    except ValueError:
        return "content_policy", sorted(c.path for c in changes if c.status != "D")
    return None


def evaluate(tree):
    candidate = reference = None
    deadline = time.monotonic() + EVALUATION_DEADLINE_SECONDS
    try:
        candidate = _Tree(tree)
        try:
            reference = _reference_tree()
        except RuntimeError:
            return 0.0, 0.0, "reference unavailable", {}
        cb = _prepare_tree(candidate.workdir, deadline)
        rb = _prepare_tree(reference.workdir, deadline)
        final = os.environ.get("FRONTIER_SUBMISSION_ROLE") == "final"
        suite = DEV + FINAL if final else DEV
        c, r, private_raw, cc, rc = _measure(cb, rb, suite, deadline)
        score, unbounded, metrics = _score_timings(c, r, suite, final, cc, rc)
        metrics["private_timing_evidence"] = {
            key: {"candidate_median_seconds": c[key],
                  "reference_median_seconds": r[key],
                  "candidate_median_congruence_seconds": cc[key],
                  "reference_median_congruence_seconds": rc[key],
                  "pairs": private_raw.get(key, [])}
            for key, *_ in suite
        }
        metrics["candidate_geometric_mean_wall_clock_seconds"] = math.exp(
            statistics.mean(math.log(c[key]) for key, *_ in suite))
        metrics["reference_geometric_mean_wall_clock_seconds"] = math.exp(
            statistics.mean(math.log(r[key]) for key, *_ in suite))
        return score, unbounded, "valid; independent guards and workloads passed", metrics
    except isolate.IsolateError:
        raise  # the sandbox could not be built: a verification failure, not a score
    except (Exception, subprocess.SubprocessError, OSError, ValueError):
        return 0.0, 0.0, "build, sandbox, deadline, or correctness failure", {}
    finally:
        for result in (candidate, reference):
            if result: result.dispose()


if __name__ == "__main__":
    import sys
    print(json.dumps(dict(zip(("score", "score_unbounded", "message", "metrics"),
                              evaluate(sys.argv[1]))), sort_keys=True))
