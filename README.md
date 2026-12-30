# Robot Experiment Investigator

A tool-calling agent that compares two robot get-up runs, inspects episode-level torque evidence, and returns a cited diagnosis.

## Measured results

The tool-calling model delivered the correct diagnosis and citations on 2/4 synthetic cases.

The model chose 2/4 correct verdicts, and 4/4 included sufficient evidence IDs. The model misclassified the tied torque pattern and the truncated run. Citation checks verify provenance and cannot establish a correct diagnosis. The single-call model passed 0/4 on the same cases and selected 2/4 correct verdicts. The iterative run assembled verified summary citations from its tool trace. The single-call response supplied its own references from the full packet.

![Benchmark pass rates with case counts](docs/results.png)

| Policy | Cases passed | Artifacts |
| --- | --- | --- |
| Deterministic reference, full suite | 20/20 | [Results and tool traces](docs/reference.json) |
| Qwen3-4B-Instruct-2507 Q4_K_M, json protocol, smoke suite | 2/4 | [Results and tool traces](docs/llm.json) |
| Same local model, single-call evidence packet | 0/4 | [Results](docs/single.json) |

The recorded run used Python 3.14.3, macOS 26.7.3, Apple M4, llama.cpp b13842, seed 42, and temperature 0. Median elapsed time was 10.6 seconds per local-model smoke case on this host and includes loopback inference and tools.

## Demo

[Watch the silent walkthrough](docs/demo.mp4) or view the recorded example below.

![Tool calls and result from a recorded example](docs/demo-terminal.png)

### Run it locally

Python 3.10+ (standard library) and the pinned Rust rollout analyzer. Cargo installs the analyzer on PATH.

```bash
git clone https://github.com/ping58972/agentic-robot-experiment-investigator.git
cd agentic-robot-experiment-investigator
cargo install --locked --git https://github.com/ping58972/rust-rollout-analyzer --rev 3140f174f1ae56a1a383da083d3c869295e9e045
python3 investigator.py demo --case r04
python3 investigator.py benchmark --suite full --out /tmp/agent-reference.json
python3 -m unittest discover -s tests -v
```

### Run with a local model

The smoke run used [Qwen3-4B-Instruct-2507 Q4_K_M](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/tree/a06e946bb6b655725eafa393f4a9745d460374c9) served by [llama.cpp b13842](https://github.com/ggml-org/llama.cpp/releases/tag/b13842). Start the server with a local GGUF file, then run the benchmark. The adapter expects an OpenAI-compatible Chat Completions endpoint.

```bash
llama-server -m /path/to/model.gguf --alias qwen3-4b-instruct --jinja --host 127.0.0.1 --port 8787 -c 32768 -np 4
python3 investigator.py benchmark --backend llm --protocol json --deadline 135 --out /tmp/agent-llm.json
```

The single-call comparison is available with `--backend single`.

The smoke suite contains r02, r03, r04, r06. Each agent run has a ten-action budget by default. The JSON protocol narrows available actions and evidence IDs using tool results already observed in the run. Saved reports include tool calls, tool results, validated answers, and token counts. Tool dispatch, completion validation, and grading run locally.

## Architecture

![Architecture from job input to verified output](docs/architecture.png)

A lower observed stand count can have several explanations. First check whether captures reached their expected row count. Then compare at-limit samples in failed episodes, and open one affected episode for supporting evidence. Each synthetic case has three baseline and three candidate episodes. The six expected labels cover a hip pattern, a knee pattern, conflicting torque evidence, truncation, unexplained failure, and stable behavior. Saturation counts are diagnostic indicators within those fixtures.

## Skills and implementation evidence

| Skill | Implementation | Code or fixture |
| --- | --- | --- |
| Cross-language tool integration | The Python adapter materializes a sandboxed CSV and invokes the existing Rust rollout analyzer with an explicit subprocess argument list. Its structured JSON becomes a model tool result. | [`investigator.py`](investigator.py) |
| Evidence-grounded triage | The host retains verified summaries for both runs, then the model selects an observed candidate episode citation when the evidence requires one. | [`investigator.py`](investigator.py) |
| Evaluation and model comparison | Case-level grading separates verdict correctness and required evidence. The single-call comparison receives the same run summaries and all candidate episode rows as one evidence packet. | [`fixtures/cases.json`](fixtures/cases.json) |
| Tool schemas and bounded execution | JSON-schema tool declarations guide the local model. The runtime independently validates arguments, counts actions, restricts the model endpoint to loopback, and captures an audit trace. | [`agent_runtime.py`](agent_runtime.py) |

**Stack** · Python · Rust · Agentic AI · Tool Calling · Robotics Telemetry · Evidence Validation · JSON Schema · llama.cpp · unittest · Git

The [machine-readable evidence index](docs/evidence.json) pairs skills, source locations, and measured artifacts.

## Scope

Labels come from deliberately constructed logs. This benchmark characterizes investigation and citation behavior on the provided cases. It establishes no causal claim about a physical robot.

This is an AI-assisted portfolio prototype. The results are reproducible benchmark observations from the specified fixtures and model.

[Rust analyzer source](https://github.com/ping58972/rust-rollout-analyzer/tree/3140f174f1ae56a1a383da083d3c869295e9e045)
