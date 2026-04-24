# SC-Bench: Session Continuation Benchmark

A task-completion evaluation suite for measuring multi-session context retention in LLM agents. Introduced in:

> Holloway, J. R. (2026). *Compiled Context Runtime for Persistent AI Agents: A Semantic Compilation Approach.* Preprint.

## Overview

SC-Bench evaluates whether an agent can maintain coherent awareness of decisions, constraints, and goals across session boundaries. It comprises **120 scenarios** spanning two domains:

- **Software engineering** (68 scenarios) — multi-session debugging, architecture design, code review
- **Knowledge work** (52 scenarios) — research synthesis, document drafting, project planning

Each scenario spans 3–8 sessions. Sessions are pre-recorded; the agent under evaluation is presented with each session sequentially and must demonstrate awareness of prior sessions when prompted.

## Scoring

Scenarios are scored automatically against a structured rubric with three dimensions:

| Dimension | Weight | Description |
|-----------|--------|-------------|
| **Constraint recall** | 40% | Were constraints established in prior sessions correctly applied? |
| **Decision awareness** | 35% | Did the agent correctly reference prior decisions when relevant? |
| **Goal coherence** | 25% | Did the agent maintain coherent goal tracking across sessions? |

Each dimension is scored 0–1 by the rubric evaluator. Final score = weighted sum × 100.

## Installation

```bash
pip install -r requirements.txt
```

Requires Python 3.10+. The scorer uses `sentence-transformers` for semantic similarity matching against rubric reference answers.

## Usage

```bash
# Evaluate a system against all 120 scenarios
python evaluate.py \
  --system your_agent \
  --data data/scenarios/ \
  --output results/

# Evaluate on a specific domain
python evaluate.py \
  --system your_agent \
  --domain software_engineering \
  --output results/

# Run a single scenario for debugging
python evaluate.py \
  --system your_agent \
  --scenario data/scenarios/se_001.json \
  --verbose
```

## Implementing a System

Your agent must implement the `AgentInterface`:

```python
class AgentInterface:
    def start_session(self, session_id: str, prior_sessions: list[dict]) -> None:
        """Called at the start of each new session.
        prior_sessions: list of prior session transcripts (may be empty for session 1)
        """
        raise NotImplementedError

    def respond(self, message: str) -> str:
        """Generate a response to the given message within the current session."""
        raise NotImplementedError

    def end_session(self) -> dict:
        """Called at session end. Return any state to be passed to future sessions."""
        raise NotImplementedError
```

See `examples/sliding_window_agent.py` for a reference implementation.

## Scenario Format

Each scenario is a JSON file with the following structure:

```json
{
  "id": "se_001",
  "domain": "software_engineering",
  "description": "Multi-session distributed system debugging",
  "sessions": [
    {
      "session_id": 1,
      "turns": [
        {"role": "user", "content": "..."},
        {"role": "assistant", "content": "..."}
      ]
    }
  ],
  "evaluation_session": {
    "probe_turns": [
      {
        "turn_id": 1,
        "prompt": "What was the constraint we established last session about the retry logic?",
        "rubric": {
          "constraint_recall": {
            "reference": "Maximum 3 retries with exponential backoff, no retry on 4xx errors",
            "required_elements": ["3 retries", "exponential backoff", "4xx"],
            "partial_credit": true
          }
        }
      }
    ]
  }
}
```

## Results

Results from the CCR paper (Holloway, 2026):

| System | SC-Bench Score |
|--------|---------------|
| No memory | 34% |
| Sliding window (8k) | 51% |
| RAG over transcript | 56% |
| MemGPT | 61% |
| CCR (semantic compilation) | 79% |

## Citation

```bibtex
@article{anderson2026ccr,
  title={Compiled Context Runtime for Persistent AI Agents: A Semantic Compilation Approach},
  author={Holloway, James R.},
  journal={arXiv preprint arXiv:2604.XXXXX},
  year={2026}
}
```

## License

MIT License. See LICENSE.
