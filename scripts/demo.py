"""Live demo: run the trained models on new job shops in a few seconds.

  python scripts/demo.py                      # average over 20 new disrupted shops
  python scripts/demo.py --seed 7             # 20 other shops (any number 0-300)
  python scripts/demo.py --watch              # follow the agent's decisions on one shop
  python scripts/demo.py --gantt              # one shop, draw rule vs GNN-PPO schedules
  python scripts/demo.py --instance ft06      # public benchmark with known optimum
  python scripts/demo.py --train              # short live PPO training (saved models untouched)
  python scripts/demo.py --scenario breakdown # static | breakdown | noise | arrival | combined

Demo shops use instance seeds 500,000 + 1000 x seed + k. Training (>= 10,000,000), validation
(900,000-900,063) and the reported test suites (100,000-499,999) never use these seeds,
so every demo shop is new to the models.
"""
import argparse
import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
T_START = time.perf_counter()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from jssp.env import JobShopSim  # noqa: E402
from jssp.evaluate import run_model, run_rule  # noqa: E402
from jssp.instances import SCENARIOS, benchmark_scenario, load_benchmarks, random_scenario  # noqa: E402
from jssp.models import ActorCritic, collate, graph_mode_for  # noqa: E402
from jssp.rules import RULES  # noqa: E402
from jssp.validate import validate_schedule  # noqa: E402

RULE_NAMES = ["FIFO", "SPT", "MWKR", "MOR", "EDD", "CR", "Random"]
MODELS = [("GNN-PPO (proposed)", "gnn_ppo"), ("MLP-PPO (no GNN)", "mlp_ppo"), ("GNN-BC (no RL)", "gnn_bc")]
BASE_SEED, MAX_SEED = 500_000, 300


def load_model(method, seed):
    folder = os.path.join(ROOT, "checkpoints", method, f"seed{seed}")
    with open(os.path.join(folder, "config.json")) as f:
        cfg = json.load(f)
    model = ActorCritic(cfg["encoder"], cfg["hidden"], cfg["layers"], cfg["heads"])
    model.load_state_dict(torch.load(os.path.join(folder, "best.pt"), map_location="cpu"))
    model.eval()
    return model, graph_mode_for(cfg["encoder"])


def line(ch="-"):
    print(ch * 78)


def run_all(scenarios, model_seed):
    """{method: list of per-shop metric dicts}; every schedule is checked by validate.py."""
    res = {r: run_rule(RULES[r], scenarios) for r in RULE_NAMES}
    for label, method in MODELS:
        model, mode = load_model(method, model_seed)
        res[label] = run_model(model, scenarios, graph_mode=mode)
    return res


def mean(rows, key):
    return float(np.mean([r[key] for r in rows]))


def print_table(res, key="objective"):
    best_rule = min(RULE_NAMES, key=lambda r: mean(res[r], key))
    ref = mean(res[best_rule], key)
    print(f"{'rank':<5}{'method':<22}{'objective J':>12}{'makespan':>10}{'tardiness':>11}"
          f"{'vs best rule':>14}")
    line()
    for i, name in enumerate(sorted(res, key=lambda n: mean(res[n], key)), 1):
        mark = " <== proposed" if name.startswith("GNN-PPO") else ""
        diff = 100 * (mean(res[name], key) / ref - 1)
        print(f"{i:<5}{name:<22}{mean(res[name], 'objective'):>12.1f}{mean(res[name], 'makespan'):>10.1f}"
              f"{mean(res[name], 'twt'):>11.0f}{diff:>+13.1f}%{mark}")
    line()
    rows = [r for v in res.values() for r in v]
    print(f"J = makespan + 0.1 x weighted tardiness (lower is better). Best rule here: {best_rule}.")
    print(f"Independent checker: {int(sum(r['feasible'] for r in rows))}/{len(rows)} schedules are feasible.")
    return best_rule


def demo_average(args):
    scs = [random_scenario(args.jobs, args.machines, SCENARIOS[args.scenario], BASE_SEED + 1000 * args.seed + k)
           for k in range(args.shops)]
    print(f"{args.shops} NEW job shops, {args.jobs} jobs x {args.machines} machines, scenario = {args.scenario}")
    print(f"  breakdowns: {sum(len(b) for s in scs for b in s.breakdowns)} sampled, "
          f"urgent jobs: {sum(s.n_jobs - s.n_initial_jobs for s in scs)}, "
          f"operations to schedule: {sum(s.n_ops for s in scs)}")
    line("=")
    res = run_all(scs, args.model_seed)
    best = print_table(res)
    g = np.array([r["objective"] for r in res["GNN-PPO (proposed)"]])
    b = np.array([r["objective"] for r in res[best]])
    print(f"GNN-PPO beats {best} on {int((g < b).sum())} of {len(g)} shops.")


def demo_watch(args):
    sc = random_scenario(args.jobs, args.machines, SCENARIOS[args.scenario], BASE_SEED + 1000 * args.seed)
    model, mode = load_model("gnn_ppo", args.model_seed)
    sim = JobShopSim(0.1, mode)
    sim.reset(sc)
    print(f"One shop, {args.jobs}x{args.machines}, scenario = {args.scenario}. The GNN-PPO agent decides which job")
    print("each free machine starts next. (p = processing time, % = policy probability)")
    line("=")
    seen_down, seen_jobs, ms = [0] * sim.m, set(range(sc.n_initial_jobs)), []
    while not sim.done:
        events = []
        for k in range(sim.m):
            for a, b in sim.down_intervals[k][seen_down[k]:]:
                events.append((a, f"  !! t={a:>5.0f}  machine M{k + 1} BREAKS DOWN, repaired at t={b:.0f}"))
            seen_down[k] = len(sim.down_intervals[k])
        for j in np.where(sim.job_arrived)[0]:
            if int(j) not in seen_jobs:
                seen_jobs.add(int(j))
                events.append((sim.release[j], f"  ++ t={sim.release[j]:>5.0f}  URGENT job J{j + 1} arrives (weight 2)"))
        for _, msg in sorted(events):
            print(msg)
        t0 = time.perf_counter()
        o = sim.observe()
        with torch.no_grad():
            logits, _ = model(collate([o], "cpu"))
        prob = torch.softmax(logits[0], -1).numpy()
        a = int(prob.argmax())
        ms.append(1000 * (time.perf_counter() - t0))
        if sim.decisions < args.steps:
            opts = "  ".join(f"J{sim.op_job[op] + 1}(p={sim.op_p[op]:.0f}, {100 * prob[i]:.0f}%)"
                             for i, op in enumerate(o["cand_ops"]))
            print(f"t={sim.t:>5.0f}  M{sim.focus + 1:<3} start J{sim.op_job[o['cand_ops'][a]] + 1:<3} from: {opts}")
        elif sim.decisions == args.steps:
            print("  ... (remaining decisions hidden, use --steps N to see more; disruptions still shown)")
        sim.step(int(o["cand_ops"][a]))
    line("=")
    m = sim.metrics()
    ok, errs = validate_schedule(sc, **sim.schedule())
    print(f"Finished: makespan = {m['makespan']:.0f}, weighted tardiness = {m['twt']:.0f}, "
          f"{m['decisions']} agent decisions, {m['forced']} forced")
    print(f"Average decision time = {np.mean(ms):.1f} ms.  Feasible schedule: {'YES' if ok else errs[:2]}")


def demo_gantt(args):
    from illustrations import gantt, mpatches, plt

    sc = random_scenario(args.jobs, args.machines, SCENARIOS[args.scenario], BASE_SEED + 1000 * args.seed)
    res = run_all([sc], args.model_seed)
    best = print_table(res)
    sims = []
    sim = JobShopSim()
    sim.reset(sc)
    while not sim.done:
        sim.step(RULES[best](sim))
    sims.append((f"Best rule on this shop ({best})", sim))
    model, mode = load_model("gnn_ppo", args.model_seed)
    sim = JobShopSim(0.1, mode)
    sim.reset(sc)
    while not sim.done:
        o = sim.observe()
        a, _, _ = model.act([o], "cpu", greedy=True)
        sim.step(int(o["cand_ops"][a[0]]))
    sims.append(("GNN-PPO (proposed)", sim))
    fig, axs = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    for ax, (title, s) in zip(axs, sims):
        gantt(s, ax, title)
    axs[1].set_xlabel("time")
    fig.legend(handles=[mpatches.Patch(color="red", alpha=0.3, label="machine breakdown"),
                        mpatches.Patch(fc="white", ec="k", hatch="//", label="urgent job")],
               loc="upper right", fontsize=8, frameon=False)
    path = os.path.join(ROOT, "results", "demo_gantt.png")
    fig.savefig(path, bbox_inches="tight", dpi=130)
    print("Gantt chart ->", path)
    if not args.no_open and hasattr(os, "startfile"):
        os.startfile(path)


def demo_instance(args):
    from jssp.cpsat import solve_cpsat

    db = load_benchmarks([args.instance])
    if args.instance not in db:
        sys.exit(f"Unknown benchmark '{args.instance}'. Examples: ft06, ft10, la01, la16, abz5, orb01, ta01")
    n, m, machines, proc, best_known = db[args.instance]
    sc = benchmark_scenario(args.instance, n, m, machines, proc)
    print(f"Public benchmark {args.instance}: {n} jobs x {m} machines, best known makespan = {best_known}")
    line("=")
    res = {k: v[0]["makespan"] for k, v in run_all([sc], args.model_seed).items()}
    cp = solve_cpsat(sc, time_limit=5.0)
    if cp:
        tag = "optimal" if cp["optimal"] else "5 s limit"
        res[f"CP-SAT offline ({tag})"] = cp["makespan"]
    print(f"{'method':<28}{'makespan':>10}{'gap to best known':>20}")
    line()
    for name, c in sorted(res.items(), key=lambda kv: kv[1]):
        print(f"{name:<28}{c:>10.0f}{100 * (c / best_known - 1):>+19.1f}%")
    line()


def demo_train(args):
    import tempfile

    from jssp.ppo import PPOConfig, train_ppo

    print("Training a NEW GNN-PPO model from random weights for 8,192 decisions (full runs use 200,000).")
    print("val_ret = mean return on 64 validation shops (higher is better); val_Cmax = makespan.")
    line("=")
    with tempfile.TemporaryDirectory() as tmp:  # never touches checkpoints/
        train_ppo(PPOConfig(seed=args.seed, total_decisions=8192, eval_every=2), tmp,
                  log=lambda msg: print(msg, flush=True))
    line("=")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0, help=f"which new shops to generate (0-{MAX_SEED})")
    ap.add_argument("--scenario", choices=list(SCENARIOS), default="combined")
    ap.add_argument("--shops", type=int, default=20, help="number of shops to average over")
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--machines", type=int, default=10)
    ap.add_argument("--model-seed", type=int, default=0, choices=range(5), help="which trained run to load")
    ap.add_argument("--watch", action="store_true", help="print the agent's decisions on one shop")
    ap.add_argument("--steps", type=int, default=15, help="decisions printed by --watch")
    ap.add_argument("--gantt", action="store_true", help="draw the schedules of one shop")
    ap.add_argument("--no-open", action="store_true", help="do not open the Gantt picture")
    ap.add_argument("--train", action="store_true", help="short live training in a temporary folder")
    ap.add_argument("--instance", help="public benchmark instance, e.g. ft06")
    args = ap.parse_args()
    if not 0 <= args.seed <= MAX_SEED or not 1 <= args.shops <= 1000:
        ap.error(f"--seed must be 0-{MAX_SEED} and --shops 1-1000 (keeps demo shops separate from training)")
    print()
    if args.train:
        demo_train(args)
    elif args.instance:
        demo_instance(args)
    elif args.watch:
        demo_watch(args)
    elif args.gantt:
        demo_gantt(args)
    else:
        demo_average(args)
    print(f"Total time: {time.perf_counter() - T_START:.1f} s (CPU only)")


if __name__ == "__main__":
    main()
