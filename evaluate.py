#!/usr/bin/env python3
"""
SC-Bench: Session Continuation Benchmark Evaluator
Introduced in: Holloway (2026), "Compiled Context Runtime for Persistent AI Agents"
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, field

try:
    from sentence_transformers import SentenceTransformer, util
    import torch
    SEMANTIC_AVAILABLE = True
except ImportError:
    SEMANTIC_AVAILABLE = False
    print("Warning: sentence-transformers not installed. Falling back to keyword matching.")


# ─── Data Structures ──────────────────────────────────────────────────────────

@dataclass
class RubricResult:
    dimension: str
    score: float          # 0.0 – 1.0
    matched_elements: list[str] = field(default_factory=list)
    missing_elements: list[str] = field(default_factory=list)
    reasoning: str = ""


@dataclass
class ScenarioResult:
    scenario_id: str
    domain: str
    session_count: int
    probe_results: list[dict]
    constraint_recall: float
    decision_awareness: float
    goal_coherence: float
    final_score: float


# ─── Scorer ───────────────────────────────────────────────────────────────────

class RubricScorer:
    WEIGHTS = {
        "constraint_recall":  0.40,
        "decision_awareness": 0.35,
        "goal_coherence":     0.25,
    }

    def __init__(self):
        self.model = None
        if SEMANTIC_AVAILABLE:
            self.model = SentenceTransformer("all-MiniLM-L6-v2")

    def score_element(self, response: str, element: str) -> float:
        """Score whether a required element is present in the response."""
        response_lower = response.lower()
        element_lower = element.lower()

        # Exact keyword match
        if element_lower in response_lower:
            return 1.0

        # Semantic match (if available)
        if self.model is not None:
            emb_response = self.model.encode(response, convert_to_tensor=True)
            emb_element  = self.model.encode(element,  convert_to_tensor=True)
            similarity = float(util.cos_sim(emb_response, emb_element))
            return 1.0 if similarity > 0.72 else (similarity / 0.72 if similarity > 0.5 else 0.0)

        return 0.0

    def score_probe(self, response: str, rubric: dict) -> dict:
        results = {}

        for dimension, spec in rubric.items():
            required = spec.get("required_elements", [])
            partial  = spec.get("partial_credit", True)

            if not required:
                results[dimension] = RubricResult(dimension=dimension, score=1.0)
                continue

            element_scores = [self.score_element(response, el) for el in required]
            matched   = [el for el, s in zip(required, element_scores) if s >= 0.5]
            missing   = [el for el, s in zip(required, element_scores) if s < 0.5]

            if partial:
                score = sum(s for s in element_scores) / len(element_scores)
            else:
                score = 1.0 if all(s >= 0.5 for s in element_scores) else 0.0

            results[dimension] = RubricResult(
                dimension=dimension,
                score=round(score, 4),
                matched_elements=matched,
                missing_elements=missing,
            )

        return results

    def aggregate(self, probe_results: list[dict]) -> dict[str, float]:
        """Aggregate per-probe rubric results into dimension scores."""
        dimension_scores: dict[str, list[float]] = {d: [] for d in self.WEIGHTS}

        for probe in probe_results:
            for dimension, result in probe.items():
                if dimension in dimension_scores:
                    dimension_scores[dimension].append(result.score)

        aggregated = {}
        for dimension, scores in dimension_scores.items():
            aggregated[dimension] = round(sum(scores) / len(scores), 4) if scores else 0.0

        final = sum(
            aggregated[d] * w for d, w in self.WEIGHTS.items()
            if d in aggregated
        )
        aggregated["final_score"] = round(final * 100, 2)
        return aggregated


# ─── Agent Interface ───────────────────────────────────────────────────────────

class AgentInterface:
    """Base class. Implement this for your system under evaluation."""

    def start_session(self, session_id: str, prior_sessions: list[dict]) -> None:
        raise NotImplementedError

    def respond(self, message: str) -> str:
        raise NotImplementedError

    def end_session(self) -> dict:
        raise NotImplementedError


# ─── Evaluator ────────────────────────────────────────────────────────────────

class Evaluator:
    def __init__(self, agent: AgentInterface, verbose: bool = False):
        self.agent = agent
        self.scorer = RubricScorer()
        self.verbose = verbose

    def run_scenario(self, scenario: dict) -> ScenarioResult:
        scenario_id   = scenario["id"]
        domain        = scenario["domain"]
        sessions      = scenario["sessions"]
        eval_session  = scenario["evaluation_session"]

        prior_states: list[dict] = []

        # Replay prior sessions
        for session in sessions:
            sid = str(session["session_id"])
            self.agent.start_session(sid, prior_states)

            for turn in session.get("turns", []):
                if turn["role"] == "user":
                    _ = self.agent.respond(turn["content"])

            state = self.agent.end_session()
            prior_states.append({"session_id": sid, "state": state, "turns": session["turns"]})

        # Evaluation session
        eval_sid = str(len(sessions) + 1)
        self.agent.start_session(eval_sid, prior_states)

        probe_results = []
        for probe in eval_session.get("probe_turns", []):
            response = self.agent.respond(probe["prompt"])

            if self.verbose:
                print(f"\n[Probe {probe['turn_id']}]")
                print(f"  Prompt:   {probe['prompt']}")
                print(f"  Response: {response[:200]}{'...' if len(response) > 200 else ''}")

            scored = self.scorer.score_probe(response, probe.get("rubric", {}))
            probe_results.append(scored)

        self.agent.end_session()

        agg = self.scorer.aggregate(probe_results)

        result = ScenarioResult(
            scenario_id=scenario_id,
            domain=domain,
            session_count=len(sessions),
            probe_results=probe_results,
            constraint_recall=agg.get("constraint_recall", 0.0),
            decision_awareness=agg.get("decision_awareness", 0.0),
            goal_coherence=agg.get("goal_coherence", 0.0),
            final_score=agg["final_score"],
        )

        if self.verbose:
            print(f"\n[Result: {scenario_id}]")
            print(f"  Constraint recall:  {result.constraint_recall:.2%}")
            print(f"  Decision awareness: {result.decision_awareness:.2%}")
            print(f"  Goal coherence:     {result.goal_coherence:.2%}")
            print(f"  Final score:        {result.final_score:.1f}")

        return result

    def run_all(self, data_dir: Path, domain: Optional[str] = None) -> list[ScenarioResult]:
        results = []
        scenario_files = sorted(data_dir.glob("*.json"))

        for path in scenario_files:
            with open(path) as f:
                scenario = json.load(f)

            if domain and scenario.get("domain") != domain:
                continue

            print(f"  Evaluating {scenario['id']} ({scenario['domain']}, {len(scenario['sessions'])} sessions)...")
            result = self.run_scenario(scenario)
            results.append(result)

        return results


# ─── CLI ──────────────────────────────────────────────────────────────────────

def load_agent(agent_path: str) -> AgentInterface:
    """Dynamically load an agent implementation from a Python file."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("agent_module", agent_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    if not hasattr(module, "Agent"):
        raise ValueError(f"{agent_path} must define an 'Agent' class inheriting AgentInterface")

    return module.Agent()


def print_summary(results: list[ScenarioResult]) -> None:
    if not results:
        print("No results.")
        return

    total    = len(results)
    avg_cr   = sum(r.constraint_recall  for r in results) / total
    avg_da   = sum(r.decision_awareness for r in results) / total
    avg_gc   = sum(r.goal_coherence     for r in results) / total
    avg_fs   = sum(r.final_score        for r in results) / total

    print("\n" + "═" * 50)
    print("SC-BENCH RESULTS")
    print("═" * 50)
    print(f"  Scenarios evaluated:   {total}")
    print(f"  Constraint recall:     {avg_cr:.1%}")
    print(f"  Decision awareness:    {avg_da:.1%}")
    print(f"  Goal coherence:        {avg_gc:.1%}")
    print(f"  ─────────────────────────────")
    print(f"  Final score:           {avg_fs:.1f} / 100")
    print("═" * 50)

    by_domain: dict[str, list[float]] = {}
    for r in results:
        by_domain.setdefault(r.domain, []).append(r.final_score)

    if len(by_domain) > 1:
        print("\nBy domain:")
        for domain, scores in sorted(by_domain.items()):
            print(f"  {domain:<30} {sum(scores)/len(scores):.1f} (n={len(scores)})")


def main():
    parser = argparse.ArgumentParser(description="SC-Bench evaluator")
    parser.add_argument("--system",   required=True, help="Path to agent Python file")
    parser.add_argument("--data",     default="data/scenarios", help="Path to scenario directory")
    parser.add_argument("--scenario", help="Evaluate a single scenario file")
    parser.add_argument("--domain",   help="Filter by domain (software_engineering|knowledge_work)")
    parser.add_argument("--output",   help="Directory to write JSON results")
    parser.add_argument("--verbose",  action="store_true")
    args = parser.parse_args()

    print(f"Loading agent from {args.system}...")
    agent = load_agent(args.system)
    evaluator = Evaluator(agent, verbose=args.verbose)

    if args.scenario:
        with open(args.scenario) as f:
            scenario = json.load(f)
        result = evaluator.run_scenario(scenario)
        print_summary([result])
    else:
        data_dir = Path(args.data)
        if not data_dir.exists():
            print(f"Error: data directory not found: {data_dir}", file=sys.stderr)
            sys.exit(1)

        print(f"Running SC-Bench from {data_dir}...")
        results = evaluator.run_all(data_dir, domain=args.domain)
        print_summary(results)

        if args.output:
            output_dir = Path(args.output)
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / "sc_bench_results.json"
            with open(output_path, "w") as f:
                json.dump(
                    [
                        {
                            "scenario_id":       r.scenario_id,
                            "domain":            r.domain,
                            "session_count":     r.session_count,
                            "constraint_recall": r.constraint_recall,
                            "decision_awareness":r.decision_awareness,
                            "goal_coherence":    r.goal_coherence,
                            "final_score":       r.final_score,
                        }
                        for r in results
                    ],
                    f, indent=2
                )
            print(f"\nResults written to {output_path}")


if __name__ == "__main__":
    main()
