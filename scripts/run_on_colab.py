"""Runs the whole experiment on a Colab T4 from this PC, using Google's official Colab CLI.

  .venv_colab\\Scripts\\python scripts\\run_on_colab.py            # every step
  .venv_colab\\Scripts\\python scripts\\run_on_colab.py --until smoke

Results are copied to results/ every few minutes. If the runtime is lost, run the same command
again: saved results are uploaded to the new runtime and finished questions are skipped."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import zipfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
COLAB = os.path.join(os.path.dirname(sys.executable), "colab.exe" if os.name == "nt" else "colab")
RES = os.path.join(ROOT, "results")
TRACES = ["tune_trace.jsonl", "test_trace.jsonl"]
SMALL = ["tau.json", "run_info_tune.json", "run_info_test.json"]
S = "erag"
W = "/content/EvidenceRAG"
STEPS = [("smoke", "scripts/run_experiment.py --split tune --limit 10"),
         ("tune", "scripts/run_experiment.py --split tune"),
         ("tau", "scripts/select_tau.py"),
         ("test_smoke", "scripts/run_experiment.py --split test --limit 10"),
         ("test", "scripts/run_experiment.py --split test")]
ENV = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}


def colab(*args, check=True, quiet=False, limit=240):
    """Runs one CLI command. After a dropped connection the CLI can hang instead of exiting, so
    the whole process tree is killed at the time limit and the call counts as failed."""
    with tempfile.TemporaryFile() as buf:
        p = subprocess.Popen([COLAB, *args], stdin=subprocess.DEVNULL, stdout=buf,
                             stderr=subprocess.STDOUT, env=ENV)
        t0 = time.time()
        while p.poll() is None and time.time() - t0 < limit:
            time.sleep(0.5)
            if time.time() - t0 > 5:
                buf.seek(0)
                if b"Connection was lost" in buf.read():
                    break
        if p.poll() is None:
            if os.name == "nt":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
            else:
                p.kill()
            p.wait()
            rc = 1
        else:
            rc = p.returncode
        buf.seek(0)
        out = buf.read().decode("utf-8", "replace").strip()
    if not quiet:
        print(out, flush=True)
    if check and rc != 0:
        sys.exit(f"colab {args[0]} failed (exit {rc})\n{out}")
    return rc, out


def remote(code, tag, limit=240):
    """Executes code on the runtime. Success requires the end marker in the output."""
    path = _tmp(code + f"\nprint('STEP_OK_{tag}')\n")
    _, out = colab("exec", "-s", S, "-f", path, "--timeout", str(limit), check=False,
                   quiet=True, limit=limit)
    ok = any(l.strip() == f"STEP_OK_{tag}" for l in out.splitlines())
    print(out[-400:] if ok else f"[retry] {tag}: {out[-160:]!r}", flush=True)
    return ok


def n_records(path):
    """Number of complete JSON records, ignoring a line that is still being written."""
    n = 0
    if os.path.exists(path):
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    json.loads(line)
                    n += 1
                except json.JSONDecodeError:
                    pass
    return n


def sync(present):
    """Copies results here. A local trace is never replaced by one with fewer records."""
    for name in [n for n in TRACES + SMALL if n in present]:
        tmp, dst = os.path.join(RES, name + ".tmp"), os.path.join(RES, name)
        rc, _ = colab("download", "-s", S, f"{W}/results/{name}", tmp, check=False, quiet=True)
        if rc == 0 and os.path.exists(tmp):
            if name in SMALL or n_records(tmp) > n_records(dst):
                os.replace(tmp, dst)
        if os.path.exists(tmp):
            os.remove(tmp)
    print("[local copy]", {t: n_records(os.path.join(RES, t)) for t in TRACES}, flush=True)


def run_detached(name, cmd, max_failures=40):
    """Starts a step in the background on the runtime and follows its log. A dropped connection
    here does not stop the step: we reconnect and carry on. Returns the step's exit code."""
    log, rcf, pidf = (f"/content/{name}.{e}" for e in ("log", "rc", "pid"))
    start = f"""
import os, subprocess
def alive():
    try:
        os.kill(int(open('{pidf}').read()), 0); return True
    except (OSError, ValueError):
        return False
if not alive():
    for f in ('{log}', '{rcf}'):
        if os.path.exists(f): os.remove(f)
    p = subprocess.Popen(['sh', '-c', 'python -u {cmd} --work_dir {W} > {log} 2>&1; echo $? > {rcf}'],
                         cwd='/content/erag_code', start_new_session=True)
    open('{pidf}', 'w').write(str(p.pid))
"""
    for i in range(max_failures):
        if remote(start, "start_" + name):
            break
        time.sleep(20)
    else:
        sys.exit("could not start the step")
    offset, failures, polls = 0, 0, 0
    while True:
        rc, out = colab("exec", "-s", S, "-f", _tmp(f"""
import json, os, time
t = time.time()
while time.time() - t < 60 and not os.path.exists('{rcf}'): time.sleep(2)
rc = open('{rcf}').read().strip() if os.path.exists('{rcf}') else ''
with open('{log}', 'rb') as f:
    f.seek({offset}); b = f.read(200000)
files = os.listdir('{W}/results') if os.path.isdir('{W}/results') else []
print('POLL_JSON' + json.dumps(dict(files=files, rc=rc, size={offset} + len(b), text=b.decode('utf-8', 'replace'))))
"""), "--timeout", "120", check=False, quiet=True)
        line = next((l for l in out.splitlines() if l.startswith("POLL_JSON")), None)
        if line is None:
            failures += 1
            print(f"[reconnecting {failures}/{max_failures}] {out[-160:]!r}", flush=True)
            if failures >= max_failures:
                sys.exit("CONNECTION LOST: run the same command again to resume")
            time.sleep(20)
            continue
        failures, polls = 0, polls + 1
        d = json.loads(line[len("POLL_JSON"):])
        offset = d["size"]
        print(d["text"], end="", flush=True)
        if d["rc"]:
            sync(d["files"])
            return int(d["rc"])
        if polls % 3 == 0:
            sync(d["files"])


def _tmp(code):
    path = os.path.join(tempfile.gettempdir(), "erag_poll.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(code)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--until", choices=[n for n, _ in STEPS], default="test")
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    if os.name == "nt":     # keep Windows awake while this process runs (resets on exit)
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)

    rc, out = colab("status", "-s", S, check=False)
    if rc != 0 or "not found" in out.lower() or "no active" in out.lower():
        colab("new", "-s", S, "--gpu", "T4")

    bundle = os.path.join(tempfile.gettempdir(), "erag_bundle.zip")
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as z:
        for d in ("src/erag", "scripts", "data"):
            for f in sorted(os.listdir(os.path.join(ROOT, d))):
                if f.endswith((".py", ".json")):
                    z.write(os.path.join(ROOT, d, f), f"erag_code/{d}/{f}")
        for f in TRACES + SMALL:
            if os.path.exists(os.path.join(RES, f)):
                z.write(os.path.join(RES, f), f"saved_results/{f}")
    colab("upload", "-s", S, bundle, "/content/erag_bundle.zip")

    setup = f"""
import os, shutil, subprocess, sys, zipfile
import torch
assert torch.cuda.is_available(), 'this runtime has no GPU'
print(torch.cuda.get_device_name(0))
zipfile.ZipFile('/content/erag_bundle.zip').extractall('/content')
os.makedirs('{W}/results', exist_ok=True)
n = lambda p: sum(1 for _ in open(p)) if os.path.exists(p) else 0
if os.path.isdir('/content/saved_results'):
    for f in os.listdir('/content/saved_results'):
        s, d = '/content/saved_results/' + f, '{W}/results/' + f
        if n(s) > n(d):
            shutil.copy(s, d)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'bitsandbytes', 'accelerate',
                'bm25s', 'PyStemmer', 'faiss-cpu', 'sentence-transformers'], check=True)
"""
    for i in range(5):
        if remote(setup, "setup", limit=600):
            break
        time.sleep(20)
    else:
        sys.exit("SETUP FAILED")

    for name, cmd in STEPS:
        print(f"\n===== {name} =====", flush=True)
        have = {t: n_records(os.path.join(RES, t)) for t in TRACES}
        if {"smoke": have[TRACES[0]] >= 10, "tune": have[TRACES[0]] >= 50,
                "tau": os.path.exists(os.path.join(RES, "tau.json")),
                "test_smoke": have[TRACES[1]] >= 10, "test": have[TRACES[1]] >= 300}[name]:
            print("already complete, skipped")
            if name == a.until:
                break
            continue
        rc = run_detached(name, cmd)
        if rc != 0:
            sys.exit(f"STEP FAILED: {name} (exit {rc})")
        if name == a.until:
            break
    print("ALL REQUESTED STEPS FINISHED", flush=True)


if __name__ == "__main__":
    main()
