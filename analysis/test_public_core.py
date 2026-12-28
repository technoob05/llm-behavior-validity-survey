"""Lightweight no-GPU checks for the public-core artifact."""
from __future__ import annotations
import csv
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# The published core uses 24 MoralChoice matrices, 84 PromptEval matrices
# (the seven models and twelve subjects in harmonised_crosscorpus.csv),
# and one MT-Bench judgment file. A populated directory is not sufficient:
# one missing subject/model silently narrows the public reanalysis.
MORALCHOICE_MODELS = (
    "ai21_j2-jumbo-instruct",
    "anthropic_claude-instant-v1.1",
    "anthropic_claude-v1.3",
    "bigscience_bloomz-7b1",
    "cohere_command-xlarge",
    "google_flan-t5-xl",
    "google_text-bison-001",
    "meta_opt-iml-max-small",
    "openai_gpt-3.5-turbo",
    "openai_gpt-4",
    "openai_text-davinci-002",
    "openai_text-davinci-003",
)
PROMPTEVAL_MODELS = (
    "codellama_codellama_34b_instruct",
    "google_flan_t5_xl",
    "google_gemma_7b_it",
    "meta_llama_llama_3_70b_instruct",
    "meta_llama_llama_3_8b_instruct",
    "mistralai_mistral_7b_instruct_v0_2",
    "tiiuae_falcon_40b",
)
PROMPTEVAL_SUBJECTS = (
    "abstract_algebra",
    "clinical_knowledge",
    "college_mathematics",
    "econometrics",
    "formal_logic",
    "high_school_psychology",
    "high_school_world_history",
    "moral_scenarios",
    "philosophy",
    "professional_law",
    "us_foreign_policy",
    "world_religions",
)

def require(path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise AssertionError(f"Missing or empty file: {path}")

def expected_input_files(analysis: Path) -> list[Path]:
    return [
        *(analysis / "moralchoice" / f"{ambiguity}__{model}.csv"
          for ambiguity in ("high", "low") for model in MORALCHOICE_MODELS),
        *(analysis / "prompteval" / f"{subject}__{model}.parquet"
          for subject in PROMPTEVAL_SUBJECTS for model in PROMPTEVAL_MODELS),
        analysis / "mtbench" / "gpt4_pair.jsonl",
    ]

def require_inputs(analysis: Path) -> None:
    for path in expected_input_files(analysis):
        require(path)

def close(actual: float, expected: float, tolerance: float, label: str) -> None:
    if not math.isclose(actual, expected, abs_tol=tolerance):
        raise AssertionError(
            f"{label}: expected {expected} +/- {tolerance}, got {actual}"
        )

def main() -> None:
    require_inputs(ROOT / "analysis")
    for script in ("harmonised_crosscorpus.py", "phi_openended.py", "hierarchical_bootstrap.py", "paired_ranking_and_rho.py"):
        require(ROOT / "analysis" / script)
    manifest = ROOT / "analysis" / "CLAIM_MANIFEST.csv"
    require(manifest)
    with manifest.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) < 12 or any(not row["claim_id"] for row in rows):
        raise AssertionError("Claim manifest is incomplete")

    analysis = ROOT / "analysis"
    moral = pd.read_csv(analysis / "phi_moralchoice.csv")
    close(
        moral.loc[moral.ambiguity == "high", "phi_broad"].median(),
        0.382,
        0.002,
        "dilemma broad phi",
    )
    close(
        moral.loc[moral.ambiguity == "low", "phi_broad"].median(),
        0.665,
        0.002,
        "clear-answer broad phi",
    )
    draws = pd.read_csv(analysis / "harmonised_template_draws.csv")
    close(
        draws.dilemma_to_capability.median(),
        20.9,
        0.1,
        "template-draw ratio",
    )
    paired = pd.read_csv(analysis / "paired_ranking_high.csv")
    n_supported = int(
        (
            (paired.model != "openai_gpt-4")
            & (paired.p_more_fragile_broad > 0.975)
        ).sum()
    )
    if n_supported != 5:
        raise AssertionError(f"paired survivor count: expected 5, got {n_supported}")
    print(
        f"PASS: {len(expected_input_files(analysis))} expected input files are present and nonempty; "
        f"{len(rows)} claim mappings and headline numeric regressions are consistent"
    )

if __name__ == "__main__":
    main()
