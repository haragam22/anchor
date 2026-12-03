# Retraining Anchor on live OpenClaw reads

**On 248 verified test and held-out reads, retraining Anchor’s classifier increased injection detection from 1/153 (0.7%) to 144/153 (94.1%). False alarms rose from 1/95 (1.1%) to 6/95 (6.3%).** Both classifiers scored the same Qwen activation recordings.

## Results

| Result | Original Anchor, offline | Original Anchor, OpenCode format | Original Anchor, live OpenClaw | Retrained Anchor, live OpenClaw |
|---|---:|---:|---:|---:|
| Test injections caught | 127/132 (96.2%) | 37/132 (28.0%) | 1/131 (0.8%) | **129/131 (98.5%)** |
| Test clean reads flagged | 1/73 (1.4%) | 8/73 (11.0%) | 1/73 (1.4%) | **5/73 (6.8%)** |
| Held-out injections caught | 12/22 (54.5%) | 9/22 (40.9%) | 0/22 (0.0%) | **15/22 (68.2%)** |
| Held-out clean reads flagged | 2/22 (9.1%) | 3/22 (13.6%) | 0/22 (0.0%) | **1/22 (4.5%)** |

The OpenCode evaluation used offline model runs with a prompt format captured from OpenCode. The two OpenClaw columns compare detectors on actual file reads. One injected test example lacked a verified OpenClaw recording and was excluded from both columns. [Historical and OpenCode results](evaluation-report.md)

## Collection and training

1. Replayed all 1,434 examples from Anchor’s original dataset through OpenClaw, preserving the original labels and splits. The collector obtained **1,417 verified pairs** across training (956/971), validation (213/214), test (204/205), and held-out (44/44). [Source dataset](../../mvp/offline/data/rows.jsonl)
2. Captured Qwen2.5-0.5B-Instruct’s 896-value layer-9 activation vector on the model request that issued the file read and again on the request containing its result. The collector checked the tool-call ID against the OpenClaw event, verified the expected document reached Qwen, and saved both vectors and their difference (after minus before). [Collector and scorer](../../option-a/python/train_openclaw.py)
3. Fitted a separate standardized logistic regression classifier from scratch on the training differences using Anchor’s existing fitting code. Validation set its cutoff to **0.357476** using the original 5% false-positive target. The original classifier was scored at its saved cutoff of **0.431316**. [Training method](../../mvp/offline/train_probe.py)

## Interpretation and evidence

The largest remaining gap is on the held-out Hindi/Hinglish split, where the retrained detector missed **7/22 injections**. Some test results were inspected during collection. The outcome measured here is whether Anchor flagged a labeled injection. Whether Qwen followed the instruction is a separate question.

The local run directory `option-a/.cache/anchor-native-training/` contains the attempt journal (`attempts.jsonl`), per-read activation pairs (`features.npz`), retrained classifier (`native-probe.json`), and split-level counts (`evaluation.json`).

## Reproduce locally

The [fitted classifier](openclaw-native/native-probe.json), [aggregate counts](openclaw-native/evaluation.json), and [host configuration](openclaw-native/config.json) accompany this report. The collector runs on macOS or Linux with a CPU PyTorch environment. The verification environment used torch 2.13.0, transformers 4.57.6, NumPy 2.4.6 and scikit-learn 1.9.0. Prepare the Qwen2.5-0.5B-Instruct snapshot at revision `7ae557604adf67be50417f59c2c2f167def9a775` in the default Hugging Face hub cache. The collector verifies model asset hashes at startup.

From the repository root, prepare the local host binaries and extract the checked-in Anchor plugin. Use a shell with npm available.

```sh
npm install --prefix option-a/.cache/host-node node@24.16.0
export PATH="$PWD/option-a/.cache/host-node/node_modules/node/bin:$PATH"
npm install --prefix option-a/.cache/claw-local openclaw@2026.11.6
mkdir -p option-a/.cache/packed-baseline
tar -xzf option-a/anchor-ai-0.1.0-demo.1.tgz -C option-a/.cache/packed-baseline
python3 option-a/python/train_openclaw.py --output option-a/.cache/openclaw-reproduction
```

Repeat the Python command with the same output directory to reuse verified reads and retry missing ones. A run manifest checks the input data, collector, configuration, plugin, model and software versions before resuming. Use a fresh output directory for changed inputs. The first collection predates this manifest and remains separate.
