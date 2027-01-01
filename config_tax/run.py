"""Run the Configuration Tax measurement on one card.

Phases, in order (the order is part of the protocol):
  1. default: vLLM defaults, every workload point, REPS_CONFIRM repetitions.
  2. search:  each of the TUNING_BUDGET configs, every point, one repetition.
  3. confirm: for each point, the best candidate re-run REPS_CONFIRM fresh times.
     The default is a candidate (its first rep stands as its search score), so an
     expert who finds nothing better keeps the default and CT is ~0, not negative.
     Only confirm runs enter the tuned side, which removes the winner's-curse bias
     of reusing the run that picked the config.
A config whose server fails to start is recorded with zero throughput and the run
goes on; it can never be selected.

Usage:
  python config_tax/run.py --card h100-sxm --out results/h100-sxm.jsonl [--dry-run]

--dry-run prints the commands without a GPU. Tested only in dry-run mode so far.
"""
import argparse, json, os, subprocess, sys, time, urllib.request
sys.path.insert(0, os.path.dirname(__file__))
from protocol import MODEL, DTYPE, DEFAULT, POINTS, REPS_CONFIRM, SLO, tuning_configs, num_prompts

PORT = 8011


def server_cmd(cfg):
    cmd = ["vllm", "serve", MODEL, "--dtype", DTYPE, "--port", str(PORT), "--seed", "0"]
    for k, v in cfg.items():
        if isinstance(v, bool):
            cmd.append(f"--{k}" if v else f"--no-{k}")
        else:
            cmd += [f"--{k}", str(v)]
    return cmd


def bench_cmd(p, result_file):
    n = num_prompts(p["concurrency"])
    return ["vllm", "bench", "serve", "--model", MODEL, "--port", str(PORT),
            "--dataset-name", "random", "--random-input-len", str(p["input_len"]),
            "--random-output-len", str(p["output_len"]), "--num-prompts", str(n),
            "--max-concurrency", str(p["concurrency"]), "--ignore-eos",
            "--goodput", f"ttft:{SLO['ttft_ms']}", f"tpot:{SLO['tpot_ms']}",
            "--save-result", "--result-filename", result_file, "--seed", "0"]


def wait_ready(proc, timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM server exited with code {proc.returncode}")
        try:
            urllib.request.urlopen(f"http://localhost:{PORT}/health", timeout=5)
            return
        except Exception:
            time.sleep(5)
    raise RuntimeError("vLLM server did not become healthy")


def run_phase(phase, config_id, cfg, points, reps, out, card, dry):
    if dry:
        print(" ".join(server_cmd(cfg)))
        for p in points:
            print("   ", " ".join(bench_cmd(p, "/tmp/r.json")), f"x{reps}")
        return
    srv = subprocess.Popen(server_cmd(cfg))
    try:
        try:
            wait_ready(srv)
        except RuntimeError as e:
            for p in points:
                out.write(json.dumps({"card": card, "phase": phase, "config_id": config_id, "config": cfg,
                                      "point_id": p["point_id"], "rep": 0, "output_throughput": 0.0,
                                      "request_goodput": 0.0, "server_error": str(e)}) + "\n")
            out.flush()
            print(f"# {config_id}: {e}; recorded as zero and skipped", file=sys.stderr)
            return
        for p in points:
            for rep in range(reps):
                tmp = f"/tmp/ct_{config_id}_{p['point_id']}_{rep}.json"
                subprocess.run(bench_cmd(p, tmp), check=True)
                r = json.load(open(tmp))
                row = {"card": card, "phase": phase, "config_id": config_id, "config": cfg,
                       "point_id": p["point_id"], "rep": rep,
                       "output_throughput": r.get("output_throughput"),
                       "request_goodput": r.get("request_goodput"),
                       "median_ttft_ms": r.get("median_ttft_ms"),
                       "median_tpot_ms": r.get("median_tpot_ms")}
                out.write(json.dumps(row) + "\n"); out.flush()
    finally:
        srv.terminate(); srv.wait()


def best_per_point(path):
    """Best candidate per point. Candidates: every search config, plus the default,
    scored by its first repetition (one rep, like every search config)."""
    best = {}
    for line in open(path):
        r = json.loads(line)
        if not (r["phase"] == "search" or (r["phase"] == "default" and r["rep"] == 0)):
            continue
        k = r["point_id"]
        if k not in best or r["output_throughput"] > best[k][1]:
            best[k] = (r["config_id"], r["output_throughput"], r["config"])
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--card", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cfgs = tuning_configs()
    version = "dry-run" if a.dry_run else subprocess.run(["vllm", "--version"], capture_output=True, text=True).stdout.strip()
    out = sys.stdout if a.dry_run else open(a.out, "a")
    out.write(json.dumps({"phase": "header", "card": a.card, "vllm_version": version}) + "\n")
    run_phase("default", "default", DEFAULT, POINTS, REPS_CONFIRM, out, a.card, a.dry_run)
    for i, cfg in enumerate(cfgs):
        run_phase("search", f"s{i:02d}", cfg, POINTS, 1, out, a.card, a.dry_run)
    if a.dry_run:
        print(f"# confirm: best search config per point, {REPS_CONFIRM} reps each")
        return
    out.close()
    best = best_per_point(a.out)
    by_cfg = {}
    for pid, (cid, _, cfg) in best.items():
        by_cfg.setdefault(cid, (cfg, []))[1].append(next(p for p in POINTS if p["point_id"] == pid))
    now = subprocess.run(["vllm", "--version"], capture_output=True, text=True).stdout.strip()
    if now != version:
        raise SystemExit(f"vLLM changed mid-run ({version} -> {now}); H3 protocol void for this file")
    with open(a.out, "a") as out:
        for cid, (cfg, pts) in by_cfg.items():
            run_phase("confirm", cid, cfg, pts, REPS_CONFIRM, out, a.card, False)


if __name__ == "__main__":
    main()
