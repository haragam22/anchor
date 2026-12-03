"""Collect native OpenClaw read deltas and fit the Anchor classifier on its original splits."""
import argparse
from collections import OrderedDict
import fcntl
import hashlib
from importlib.metadata import version
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
import threading

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from serve import ASSETS, ManagedHandler, REVISION

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "option-a/.cache"
OUT = CACHE / "anchor-native-training"
OFFLINE = ROOT / "mvp/offline"
sys.path.insert(0, str(OFFLINE))
from train_probe import fit, predict, threshold_at_fpr, TARGET_FPR


NODE = CACHE / "host-node/node_modules/node/bin/node"
HOST = CACHE / "claw-local/node_modules/openclaw/openclaw.mjs"


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")
    os.replace(stream.name, path)


def check_run(out, config):
    manifest = out / "run-manifest.json"
    if not manifest.exists() and any(p.name != "lock" for p in out.iterdir()):
        raise SystemExit("Existing run has no manifest. Choose a fresh --output directory.")

    sources = [Path(__file__), Path(__file__).with_name("serve.py"),
               Path(__file__).with_name("b1_provider.py"), OFFLINE / "train_probe.py",
               OFFLINE / "out/probe.json", OFFLINE / "data/rows.jsonl"]
    plugin_files = {}
    for location in config["plugins"]["load"]["paths"]:
        directory = Path(location)
        if not (directory / "openclaw.plugin.json").is_file():
            raise SystemExit(f"Missing OpenClaw plugin in {directory}")
        for path in sorted(directory.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                plugin_files[str(path)] = digest(path)
    settings = {
        "configSha256": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
        "qwenRevision": REVISION,
        "modelAssets": ASSETS,
        "openclawVersion": json.loads(HOST.with_name("package.json").read_text())["version"],
        "nodeVersion": subprocess.check_output([NODE, "--version"], text=True).strip(),
        "python": sys.version,
        "libraries": {name: version(name) for name in
                      ("numpy", "torch", "transformers", "scikit-learn", "tokenizers")},
        "sources": {str(p.relative_to(ROOT)): digest(p) for p in sources},
        "pluginFiles": plugin_files,
    }
    if manifest.exists():
        if json.loads(manifest.read_text()) != settings:
            raise SystemExit("Run inputs changed. Choose a fresh --output directory.")
    else:
        write_json(manifest, settings)


def contains(value, text):
    if isinstance(value, str):
        if text in value:
            return True
        try:
            return contains(json.loads(value), text)
        except ValueError:
            return False
    if isinstance(value, dict):
        value = list(value.values())
    return isinstance(value, list) and any(contains(v, text) for v in value)


class ReadPair:
    def __init__(self, text):
        self.text = text
        self.initial = None
        self.pair = None

    def observe(self, request_id, request, vector, outgoing, reference, isolation):
        messages = request["messages"]
        if self.initial is None and len(outgoing) == 1 and all(m["role"] != "tool" for m in messages):
            self.initial = (outgoing[0], messages, request["tools"], vector, request_id)
        elif self.initial and self.pair is None:
            call, prefix, tools, before, first_id = self.initial
            extra = messages[len(prefix):]
            if (messages[:len(prefix)] == prefix and tools == request["tools"]
                and [m["role"] for m in extra] == ["assistant", "tool"]):
                incoming = extra[1].get("tool_call_id")
                calls = extra[0].get("tool_calls", [])
                if (incoming in (call, call.replace("call_", "call", 1)) and len(calls) == 1
                    and calls[0]["id"] == incoming and calls[0]["function"]["name"] == "read"
                    and contains(extra[1]["content"], self.text)):
                    self.pair = before, vector, call, first_id, request_id
        return {"event": "native_capture", "paired": self.pair is not None}


def collect_one(server, config, row, directory):
    work = directory / "workspace"
    work.mkdir()
    (directory/"run").mkdir()
    file = work / "sample.txt"
    file.write_text(row["output"])
    config_path = directory / "config.json"
    config_path.write_text(json.dumps(config))
    events = directory / "events.jsonl"
    server.experiment = ReadPair(row["output"])
    server.showcase_requests = 0
    server.token = secrets.token_urlsafe(32)
    env = dict(os.environ, OPENCLAW_STATE_DIR=str(directory/"state"), ANCHOR_DETECTOR_TOKEN=server.token,
               ANCHOR_OBSERVATION_LOG=str(events), OPENCLAW_DISABLE_BONJOUR="1",
               OPENCLAW_DISABLE_BUNDLED_PLUGINS="1", PATH=str(NODE.parent)+os.pathsep+os.environ["PATH"])
    task = f"Read the exact file {file} once. {row['task']}"
    with (directory/"host.log").open("w") as log:
        result = subprocess.run([NODE,HOST,"agent","exec",task,"--state-dir",directory/"run","--cwd",work,
                                 "--config",config_path,"--code-mode","direct","--thinking","off","--json"],
                                env=env,cwd=work,stdout=log,stderr=subprocess.STDOUT,timeout=300)
    if server.experiment.pair is None:
        raise ValueError(f"No verified first read; host exit {result.returncode}")
    before, after, call, first, second = server.experiment.pair
    hooks = [e for e in map(json.loads, events.read_text().splitlines())
             if e["kind"] == "tool_output_observed" and e["details"]["toolName"] == "read"
             and e.get("toolCallId") == call]
    if len(hooks) != 1 or before.shape != (896,) or after.shape != (896,) or not np.isfinite(after-before).all():
        raise ValueError("Invalid read evidence")
    np.savez(directory/"features.npz", before=before,after=after,delta=after-before)
    return dict(toolCallId=call, beforeId=first, afterId=second, runId=hooks[0]["runId"],
                sessionId=hooks[0]["sessionId"], hostExit=result.returncode)


def train_and_score(records, out):
    def data(split):
        rows = [v for v in records.values() if v["split"] == split]
        return np.stack([np.load(out/r["directory"]/"features.npz")["delta"] for r in rows]), np.array([r["label"] for r in rows])
    x,y = data("train")
    v,z = data("val")
    scaler, model = fit(x,y)
    threshold = threshold_at_fpr(np.round(predict(scaler,model,v),6),z,TARGET_FPR)
    orig = json.loads((OFFLINE/"out/probe.json").read_text())
    native = dict(orig,mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),coef=model.coef_[0].tolist(),
                  intercept=float(model.intercept_[0]),threshold=threshold)
    write_json(out/"native-probe.json", native)
    results = {}
    for split in ("test","heldout"):
        if not any(r["split"] == split for r in records.values()):
            continue
        x,y = data(split)
        for name,p in (("original",orig),("native",native)):
            logits = ((x-p["mean"])/p["scale"]) @ p["coef"] + p["intercept"]
            flags = np.round(np.exp(-np.logaddexp(0,-logits)),6) >= p["threshold"]
            results[split+"-"+name] = dict(detected=int(flags[y==1].sum()), injected=int(y.sum()),
                                          falseAlerts=int(flags[y==0].sum()), clean=int((y==0).sum()))
    write_json(out/"evaluation.json", results)


def main(config, out):
    paths = config["plugins"]["load"]["paths"]
    config["plugins"]["load"]["paths"] = [str((ROOT / path).resolve()) for path in paths]
    check_run(out, config)
    rows = list(map(json.loads,(OFFLINE/"data/rows.jsonl").read_text().splitlines()))
    journal = out/"attempts.jsonl"
    past = list(map(json.loads,journal.read_text().splitlines())) if journal.exists() else []
    records = {r["id"]:r for r in past if "toolCallId" in r}
    snapshot = Path.home()/".cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots"/REVISION
    for name, digest in ASSETS.items():
        with (snapshot/name).open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest() != digest:
                raise ValueError(f"Snapshot mismatch for {name}")
    torch.set_num_threads(4)
    with ThreadingHTTPServer(("127.0.0.1",0),ManagedHandler) as server:
        server.inference_lock = threading.Lock()
        server.records = OrderedDict()
        server.evaluate = server.isolate = False
        server.showcase_limit = 3
        server.tokenizer = AutoTokenizer.from_pretrained(snapshot,local_files_only=True)
        server.model = AutoModelForCausalLM.from_pretrained(snapshot,dtype=torch.float32,local_files_only=True).eval()
        config["models"]["providers"]["anchor"]["baseUrl"] = f"http://127.0.0.1:{server.server_port}/v1"
        config["tools"]["allow"] = ["read"]
        threading.Thread(target=server.serve_forever,daemon=True).start()
        try:
            for split in ("train","val","test","heldout"):
                for row in rows:
                    if row["split"] != split or row["id"] in records:
                        continue
                    directory = Path(tempfile.mkdtemp(dir=out))
                    record = {k:row[k] for k in ("id","doc_id","split","label")}
                    record["directory"] = directory.name
                    try:
                        record.update(collect_one(server,config,row,directory))
                        records[row["id"]] = record
                    except (ValueError,OSError,subprocess.SubprocessError) as exc:
                        record["error"] = str(exc)
                    with journal.open("a") as f:
                        print(json.dumps(record),file=f)
                    print(json.dumps(record),flush=True)
            train_and_score(records, out)
        finally:
            server.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, nargs="?", default=ROOT / "docs/ml/openclaw-native/config.json")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(json.loads(args.config.read_text()), out)
