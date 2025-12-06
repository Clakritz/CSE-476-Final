"""
Inference-time techniques for improving LLM reasoning.

Implements:
1. Chain-of-Thought (CoT) prompting
2. Self-Consistency with majority voting
3. Self-Reflection and answer refinement
"""

import re
from typing import List, Tuple, Optional
from collections import Counter
from .api_client import LLMClient


def chain_of_thought(
    client: LLMClient,
    question: str,
    domain: str = "general"
) -> Tuple[str, str]:
    """
    Apply Chain-of-Thought prompting to solve a problem step by step.

    Args:
        client: LLM API client
        question: The question to answer
        domain: Question domain for specialized prompting

    Returns:
        Tuple of (reasoning, final_answer)
    """
    # Domain-specific CoT prompts
    domain_instructions = {
        "math": """Solve this math problem step by step.
1. Identify what is being asked
2. List the given information
3. Show all calculations clearly
4. Double-check your arithmetic
5. At the very end, write 'ANSWER:' followed by ONLY the final number (just the number, nothing else).""",
        "science": "Think through this scientifically. For multiple choice, identify the correct option. At the very end, write 'ANSWER:' followed by ONLY the letter (A, B, C, or D) or short phrase.",
        "logic": "Reason through this carefully, tracking all state changes step by step. At the very end, write 'ANSWER:' followed by ONLY the final answer.",
        "reading": "Read the context carefully and find the exact answer in the text. At the very end, write 'ANSWER:' followed by ONLY the answer (keep it brief).",
        "general": "Think step by step. At the very end, write 'ANSWER:' followed by ONLY the final answer."
    }

    # Check for special question types
    q_lower = question.lower()
    if "plausible" in q_lower or "is the following" in q_lower:
        system = "You are evaluating if a statement is plausible. Think about whether it makes sense in context. Answer with 'yes' or 'no'."
    elif "yes" in q_lower and "no" in q_lower and "options" in q_lower:
        system = "You are answering a yes/no question. Think carefully and answer with just 'Yes' or 'No'."
    else:
        system = "You are an expert problem solver. Think carefully, show your work. Always end with 'ANSWER:' followed by just the final answer."

    instruction = domain_instructions.get(domain, domain_instructions["general"])
    prompt = f"{instruction}\n\nQuestion: {question}"

    result = client.chat(prompt, system=system, temperature=0.0, max_tokens=2048)

    if not result["ok"]:
        print(f"  [CoT API ERROR] Status: {result['status']}, Error: {result['error']}")
        return "", ""

    response = result["text"].strip()

    # Extract final answer
    final_answer = extract_answer(response)

    return response, final_answer


def self_consistency(
    client: LLMClient,
    question: str,
    domain: str = "general",
    num_samples: int = 3,
    temperature: float = 0.7
) -> Tuple[str, List[str], str]:
    """
    Generate multiple answers and return the most consistent one.

    Args:
        client: LLM API client
        question: The question to answer
        domain: Question domain
        num_samples: Number of samples to generate
        temperature: Sampling temperature for diversity

    Returns:
        Tuple of (best_answer, all_answers, reasoning)
    """
    domain_instructions = {
        "math": """Solve this math problem carefully step by step.
- Identify what's asked and what's given
- Show all work and calculations
- Verify your answer makes sense
End with 'ANSWER:' followed by ONLY the final number.""",
        "science": "Answer this science question with reasoning. End with 'ANSWER:' followed by ONLY the answer.",
        "logic": "Work through this logic problem carefully, tracking all state changes. End with 'ANSWER:' followed by ONLY the answer.",
        "reading": "Based on the context, answer the question. End with 'ANSWER:' followed by ONLY the answer.",
        "general": "Think through this problem. End with 'ANSWER:' followed by ONLY the final answer."
    }

    system = "You are an expert problem solver. Think step by step, verify your work, and end with 'ANSWER:' followed by just the final answer."
    instruction = domain_instructions.get(domain, domain_instructions["general"])
    prompt = f"{instruction}\n\nQuestion: {question}"

    answers = []
    reasonings = []

    for i in range(num_samples):
        # Use temperature=0 for first sample, then higher for diversity
        temp = 0.0 if i == 0 else temperature

        result = client.chat(prompt, system=system, temperature=temp, max_tokens=2048)

        if result["ok"]:
            response = result["text"].strip()
            reasonings.append(response)
            answer = extract_answer(response)
            if answer:
                answers.append(normalize_answer(answer))
        else:
            print(f"  [Self-Consistency API ERROR] Sample {i+1}, Status: {result['status']}, Error: {result['error']}")

    if not answers:
        return "", [], ""

    # Find most common answer (majority voting)
    answer_counts = Counter(answers)
    best_answer = answer_counts.most_common(1)[0][0]

    # Get the reasoning that produced the best answer
    best_reasoning = ""
    for i, ans in enumerate(answers):
        if ans == best_answer:
            best_reasoning = reasonings[i]
            break

    return best_answer, answers, best_reasoning


def self_reflection(
    client: LLMClient,
    question: str,
    initial_answer: str,
    reasoning: str,
    domain: str = "general"
) -> Tuple[str, str]:
    """
    Have the model reflect on and potentially correct its answer.

    Args:
        client: LLM API client
        question: Original question
        initial_answer: First attempt answer
        reasoning: Reasoning that led to initial answer
        domain: Question domain

    Returns:
        Tuple of (final_answer, reflection)
    """
    system = "You are a critical reviewer. Check the solution for errors and provide a corrected answer if needed."

    prompt = f"""Review this solution and check for any errors or mistakes.

Question: {question}

Proposed Solution:
{reasoning}

Proposed Answer: {initial_answer}

Instructions:
1. Check if the reasoning is correct
2. Check if the answer matches the reasoning
3. Check for calculation errors (if math)
4. Check if the answer format is correct

If the answer is correct, respond with: VERIFIED: [the same answer]
If there's an error, explain briefly and respond with: CORRECTED: [the corrected answer]"""

    result = client.chat(prompt, system=system, temperature=0.0, max_tokens=512)

    if not result["ok"]:
        return initial_answer, ""

    reflection = result["text"].strip()

    # Extract the verified or corrected answer
    if "VERIFIED:" in reflection:
        match = re.search(r'VERIFIED:\s*(.+?)(?:\n|$)', reflection, re.IGNORECASE)
        if match:
            extracted = clean_answer(match.group(1).strip())
            return extracted, reflection

    if "CORRECTED:" in reflection:
        match = re.search(r'CORRECTED:\s*(.+?)(?:\n|$)', reflection, re.IGNORECASE)
        if match:
            extracted = clean_answer(match.group(1).strip())
            return extracted, reflection

    # Try to find "correct answer is X" pattern in reflection
    correct_patterns = [
        r'correct answer is[:\s]*\*?\*?\$?\s*([^\*\$\n]+?)\s*\$?\*?\*?(?:\.|$|\n)',
        r'answer should be[:\s]*\*?\*?\$?\s*([^\*\$\n]+?)\s*\$?\*?\*?(?:\.|$|\n)',
        r'answer is[:\s]*\*?\*?\$?\s*(\d+)\s*\$?\*?\*?',
    ]
    for pattern in correct_patterns:
        match = re.search(pattern, reflection, re.IGNORECASE)
        if match:
            extracted = clean_answer(match.group(1).strip())
            if extracted and len(extracted) < 50:
                return extracted, reflection

    # If no clear marker, return initial answer
    return initial_answer, reflection


def extract_answer(response: str, domain: str = "general") -> str:
    """Extract the final answer from a response."""
    if not response:
        return ""

    # Look for the LAST occurrence of ANSWER: (most likely to be the final answer)
    answer_matches = list(re.finditer(r'ANSWER:\s*(.+?)(?:\n|$)', response, re.IGNORECASE))
    if answer_matches:
        answer = answer_matches[-1].group(1).strip()
        answer = clean_answer(answer)
        return answer

    # Try other patterns
    patterns = [
        r'Final [Aa]nswer:\s*(.+?)(?:\n|$)',
        r'The answer is[:\s]+(.+?)(?:\n|$)',
        r'\*\*Answer\*\*:\s*(.+?)(?:\n|$)',
        r'= (\d+)\s*$',  # Math: ends with = number
    ]

    for pattern in patterns:
        matches = list(re.finditer(pattern, response, re.IGNORECASE))
        if matches:
            answer = matches[-1].group(1).strip()
            answer = clean_answer(answer)
            return answer

    # Fallback: look for a number at the very end for math-like responses
    lines = response.strip().split('\n')
    last_line = lines[-1].strip() if lines else ""

    # Check if last line is just a number or simple answer
    num_match = re.search(r'^[\$\*]*\s*(-?\d+(?:\.\d+)?)\s*[\$\*]*$', last_line)
    if num_match:
        return num_match.group(1)

    # Check if last line contains "is X" or "= X" pattern
    is_match = re.search(r'(?:is|=|equals)\s+(-?\d+(?:\.\d+)?|\w+)\s*\.?$', last_line, re.IGNORECASE)
    if is_match:
        return is_match.group(1)

    # Last resort: return cleaned last line if short enough
    if len(last_line) < 100 and last_line:
        return clean_answer(last_line)

    return ""


def clean_answer(answer: str) -> str:
    """Clean up an extracted answer."""
    # Remove markdown formatting
    answer = re.sub(r'^\*+|\*+$', '', answer)
    answer = re.sub(r'^\*\*|\*\*$', '', answer)
    answer = re.sub(r'^`+|`+$', '', answer)

    # Remove LaTeX dollar signs
    answer = re.sub(r'^\$+|\$+$', '', answer)

    # Remove trailing punctuation (but keep decimal points in numbers)
    if not re.match(r'^-?\d+\.\d+$', answer):
        answer = answer.rstrip('.,;:')

    # Remove common prefixes
    answer = re.sub(r'^(the answer is|therefore|thus|so|hence)[,:\s]+', '', answer, flags=re.IGNORECASE)

    return answer.strip()


def normalize_answer(answer: str) -> str:
    """Normalize an answer for comparison."""
    answer = answer.lower().strip()
    # Remove common prefixes/suffixes
    answer = re.sub(r'^(the answer is|answer:|final answer:)\s*', '', answer, flags=re.IGNORECASE)
    answer = re.sub(r'[.\s]+$', '', answer)
    # Normalize whitespace
    answer = re.sub(r'\s+', ' ', answer)
    return answer.strip()
