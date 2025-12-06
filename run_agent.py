#!/usr/bin/env python3
"""
Main script to run the reasoning agent on test data and generate answers.

Usage:
    python run_agent.py                    # Run on test data
    python run_agent.py --dev              # Run on dev data (for testing)
    python run_agent.py --dev --limit 10   # Run on first 10 dev questions
    python run_agent.py --resume           # Resume from existing answers file
    python run_agent.py --fast             # Fast mode (fewer API calls)
    python run_agent.py --verbose          # Show detailed output
"""

import json
import argparse
import time
from pathlib import Path
from typing import List, Dict, Any

from agent import ReasoningAgent, LLMClient


# File paths
TEST_DATA_PATH = Path("cse_476_final_project_test_data.json")
DEV_DATA_PATH = Path("cse476_final_project_dev_data.json")
OUTPUT_PATH = Path("cse_476_final_project_answers.json")


def load_questions(path: Path) -> List[Dict[str, Any]]:
    """Load questions from JSON file."""
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Input file must contain a list of question objects.")
    return data


def load_existing_answers(path: Path) -> List[Dict[str, str]]:
    """Load existing answers for resume functionality."""
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except:
        return []


def save_answers(answers: List[Dict], path: Path):
    """Save answers to file."""
    with path.open("w", encoding="utf-8") as f:
        json.dump(answers, f, ensure_ascii=False, indent=2)


def validate_answers(questions: List[Dict], answers: List[Dict]) -> None:
    """Validate answer format matches requirements."""
    if len(questions) != len(answers):
        raise ValueError(
            f"Mismatched lengths: {len(questions)} questions vs {len(answers)} answers."
        )

    for idx, answer in enumerate(answers):
        if "output" not in answer:
            raise ValueError(f"Missing 'output' field for answer index {idx}.")
        if not isinstance(answer["output"], str):
            raise TypeError(
                f"Answer at index {idx} has non-string output: {type(answer['output'])}"
            )
        if len(answer["output"]) >= 5000:
            raise ValueError(
                f"Answer at index {idx} exceeds 5000 characters ({len(answer['output'])} chars)."
            )


def run_agent(
    questions: List[Dict],
    output_path: Path,
    verbose: bool = False,
    limit: int = None,
    resume: bool = False,
    fast_mode: bool = False
) -> List[Dict[str, str]]:
    """
    Run the reasoning agent on all questions.

    Args:
        questions: List of question dictionaries
        output_path: Path to save answers
        verbose: Whether to print progress
        limit: Maximum number of questions to process (None = all)
        resume: Whether to resume from existing answers
        fast_mode: Use fewer API calls per question

    Returns:
        List of answer dictionaries with "output" key
    """
    # Initialize client and agent
    client = LLMClient()

    if fast_mode:
        # Fast mode: 2 samples, no reflection = ~2 API calls per question
        agent = ReasoningAgent(
            client=client,
            use_self_consistency=True,
            use_reflection=False,
            consistency_samples=2,
            max_calls_per_question=5,
            verbose=verbose
        )
    else:
        # Normal mode: 2 samples + reflection = ~3 API calls per question
        agent = ReasoningAgent(
            client=client,
            use_self_consistency=True,
            use_reflection=True,
            consistency_samples=2,
            max_calls_per_question=8,
            verbose=verbose
        )

    # Load existing answers if resuming
    answers = []
    start_idx = 0
    if resume:
        answers = load_existing_answers(output_path)
        start_idx = len(answers)
        if start_idx > 0:
            print(f"Resuming from question {start_idx + 1} (found {start_idx} existing answers)")

    questions_to_process = questions[:limit] if limit else questions
    total = len(questions_to_process)

    if start_idx >= total:
        print("All questions already answered!")
        return answers

    print(f"Processing questions {start_idx + 1} to {total}...")
    start_time = time.time()

    # Track rate limiting
    consecutive_slow = 0

    for idx in range(start_idx, total):
        question_obj = questions_to_process[idx]
        question = question_obj.get("input", "")

        if verbose:
            print(f"\n{'='*60}")
            print(f"Question {idx + 1}/{total}")
            print(f"Input: {question[:200]}...")

        q_start = time.time()

        try:
            result = agent.solve(question)
            answer = result["answer"]

            if verbose:
                print(f"Domain: {result['domain']}")
                print(f"Answer: {answer}")
                print(f"Confidence: {result['confidence']:.2f}")
                print(f"API calls: {result['calls_used']}")

        except Exception as e:
            print(f"Error on question {idx + 1}: {e}")
            answer = ""

        answers.append({"output": answer})

        q_elapsed = time.time() - q_start

        # Detect rate limiting (if question took > 30 seconds)
        if q_elapsed > 30:
            consecutive_slow += 1
            if consecutive_slow >= 3:
                print(f"  [Rate limited - adding delay]")
                time.sleep(5)  # Add extra delay when rate limited
        else:
            consecutive_slow = 0

        # Save progress every 50 questions
        if (idx + 1) % 50 == 0:
            save_answers(answers, output_path)
            print(f"  [Progress saved to {output_path}]")

        # Progress update every 10 questions
        if (idx + 1) % 10 == 0:
            elapsed = time.time() - start_time
            processed = idx + 1 - start_idx
            rate = processed / elapsed if elapsed > 0 else 0
            remaining = (total - idx - 1) / rate if rate > 0 else 0
            print(f"Progress: {idx + 1}/{total} ({100*(idx+1)/total:.1f}%) - "
                  f"Rate: {rate*60:.1f} q/min - ETA: {remaining/60:.1f} minutes")

        # Small delay between questions
        time.sleep(0.2)

    elapsed = time.time() - start_time
    print(f"\nCompleted {total - start_idx} questions in {elapsed/60:.1f} minutes")

    return answers


def evaluate_dev(questions: List[Dict], answers: List[Dict], verbose: bool = False) -> float:
    """Evaluate answers against dev data expected outputs."""
    correct = 0
    total = len(answers)

    for idx, (q, a) in enumerate(zip(questions, answers)):
        expected = q.get("output", "").strip().lower()
        got = a.get("output", "").strip().lower()
        is_correct = expected == got

        if verbose and not is_correct:
            print(f"Q{idx + 1} WRONG: expected='{expected}', got='{got}'")

        if is_correct:
            correct += 1

    accuracy = correct / total if total > 0 else 0
    print(f"\nAccuracy: {correct}/{total} ({100*accuracy:.1f}%)")
    return accuracy


def main():
    parser = argparse.ArgumentParser(description="Run reasoning agent on test data")
    parser.add_argument("--dev", action="store_true",
                       help="Run on dev data instead of test data")
    parser.add_argument("--limit", type=int, default=None,
                       help="Limit number of questions to process")
    parser.add_argument("--verbose", "-v", action="store_true",
                       help="Show detailed output")
    parser.add_argument("--output", type=str, default=None,
                       help="Output file path")
    parser.add_argument("--resume", "-r", action="store_true",
                       help="Resume from existing answers file")
    parser.add_argument("--fast", "-f", action="store_true",
                       help="Fast mode - fewer API calls (no reflection)")

    args = parser.parse_args()

    # Select input file
    input_path = DEV_DATA_PATH if args.dev else TEST_DATA_PATH
    output_path = Path(args.output) if args.output else OUTPUT_PATH

    print(f"Loading questions from {input_path}...")
    questions = load_questions(input_path)
    print(f"Loaded {len(questions)} questions")

    if args.fast:
        print("Running in FAST mode (2 samples, no reflection)")

    # Run the agent
    answers = run_agent(
        questions,
        output_path,
        verbose=args.verbose,
        limit=args.limit,
        resume=args.resume,
        fast_mode=args.fast
    )

    # Validate and save
    validate_answers(questions[:len(answers)], answers)
    save_answers(answers, output_path)
    print(f"\nSaved {len(answers)} answers to {output_path}")

    # Evaluate if using dev data
    if args.dev:
        print("\nEvaluating against expected outputs...")
        evaluate_dev(questions[:len(answers)], answers, verbose=args.verbose)


if __name__ == "__main__":
    main()
