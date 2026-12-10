# Tool Calling Lab

<!-- at-a-glance -->
[![ci](https://github.com/pavan139/tool-calling-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/pavan139/tool-calling-lab/actions/workflows/ci.yml) ![license: MIT](https://img.shields.io/badge/license-MIT-blue)

| | |
| --- | --- |
| **Problem** | A tool call can parse and still be wrong: missing item, illegal route, dropped action. |
| **Result** | Execution-based scoring feeds LoRA SFT and DPO data; 40 tests, including bitwise-identical resume checks on tiny weights. |
| **Try it** | `pip install -e .` then `python -m tool_calling_lab evaluate --count 36 --output artifacts/reference.json` |
<!-- /at-a-glance -->


```text
Go 2 cells east. Pick up ruby.
          |
          v
move(direction="east", steps=2), pick(item="ruby")
```

Compiling the sentence is only the first check. The item must exist at the destination, the route must stay inside the grid, and a response must preserve the requested actions. This repository keeps those checks separate from model generation, then uses them to create supervised and preference-training data.

## Run the robot simulator

The simulator and reference experiment need only Python 3.11 or later:

```bash
python -m pip install -e .
python -m tool_calling_lab evaluate --count 36 --output artifacts/reference.json
python -m tool_calling_lab preferences --split train --count 12 --output artifacts/preferences.json
```

The first command scores a handwritten controlled-language compiler. Its 36/36 reference result checks the dataset and the executor; it does not measure learned accuracy. A JSON-valid program can still fail execution, and a program that ends in the correct position can still omit a required pickup. The reports keep these cases separate.

The robot has `move`, `pick`, and `drop` tools on a 7 by 7 grid. A response can make at most eight calls, and each move covers one to three cells. The executor checks the intermediate cells and returns a new state only if the whole program succeeds. It has no shell or filesystem tools.

## Train with LoRA SFT and DPO

The optional `ml` extra adds completion-only LoRA SFT and a DPO objective implemented in this repository. You need a local causal-model checkpoint:

```bash
python -m pip install -e '.[ml]'
python -m tool_calling_lab train --model /path/to/local-model --count 72 --steps 20 --output artifacts/sft
python -m tool_calling_lab dpo-train --model /path/to/local-model --initial-adapter artifacts/sft --count 36 --steps 20 --output artifacts/dpo
python -m tool_calling_lab dpo-evaluate --model /path/to/local-model --checkpoint artifacts/dpo --split validation --count 12 --output artifacts/validation.json
```

Rewards for DPO pairs come from independent state labels and canonical action traces. The policy and the frozen reference score completion tokens, including EOS, with prompt and padding tokens masked. Each DPO checkpoint commits the adapter, optimizer state, RNG state, and the data and configuration identities together. You can resume a run by raising the requested total steps. A resume that changes the training data or objective settings is rejected.

The controlled-language task families are held out by composition:

| Split | Move/pick/drop signatures |
| --- | --- |
| Train | `M`, `MP`, `MPMD` |
| Validation | `MMP`, `MPM` |
| Test | `MMPMD`, `MPMMD`, `MMPMMD` |

Phrases and item vocabularies also differ by split. The reference compiler knows all families. The splits test the compositions listed above; they do not measure open-ended language understanding.

```mermaid
flowchart LR
  A[Instruction and initial state] --> B[Reference compiler or local model]
  B --> C[JSON contract and robot execution]
  L[Independent goal and action labels] --> C
  C --> P[Strict chosen and rejected pairs]
  P --> D[Policy and frozen-reference DPO]
  D --> K[Atomic resumable adapter checkpoint]
```

## Read the implementation

```text
src/tool_calling_lab/robot.py       Tool schemas, worlds and execution scoring
src/tool_calling_lab/preferences.py Execution-ranked pairs
src/tool_calling_lab/dpo.py         Objective, optimizer and checkpoints
recipes/                           Reference experiment settings
samples/                           Recorded outputs and tiny-model evidence
notes/                             Contracts, algorithms and run records
bin/dpo_smoke.py                    Bounded local optimizer experiment
tests/                             Parser, data, gradient and resume checks
```

[Preference optimization](notes/preference-optimization.md) gives the likelihood equations and checkpoint protocol. [Robot execution](notes/robot-execution.md) defines the action boundary. The longer [command reference](notes/command-reference.md) covers base/adapter comparison and token limits.

## Reproduce the recorded checks

```bash
python -m pip install -e . -r requirements-dev.txt
RUN_ML_SMOKE=1 PYTHONPATH=src python -m unittest discover -s tests -v
python bin/check_training.py --require-lint --wheel
```

The recorded suite has 40 tests. The opt-in checks build tiny random weights locally, run SFT and DPO updates on them, and check that interrupted and resumed CPU optimization matches an uninterrupted run bitwise. The two-step DPO run scored 0/2 on held-out execution, and [its record](samples/dpo-integration-smoke.json) is kept unchanged. No pretrained adaptation gain or GPU performance result has been measured.

[Checks and reproduction](notes/checks-and-reproduction.md) explains skipped versus executed tests. Read [sharing checkpoints](notes/sharing-checkpoints.md) before you prepare an archive or GitHub release.
