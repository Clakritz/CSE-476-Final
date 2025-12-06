"""
Domain detection for routing questions to specialized handlers.

Detects question types:
- math: Mathematical problems, equations, calculations
- science: Physics, chemistry, biology questions
- logic: Puzzles, deduction, tracking state
- reading: Reading comprehension with context
- general: Everything else
"""

import re
from typing import Tuple


def detect_domain(question: str) -> Tuple[str, float]:
    """
    Detect the domain/type of a question.

    Args:
        question: The input question text

    Returns:
        Tuple of (domain_name, confidence_score)
    """
    question_lower = question.lower()

    # Check for reading comprehension (has context)
    if has_context(question):
        return "reading", 0.9

    # Check for math (lower threshold since math questions vary a lot)
    math_score = get_math_score(question, question_lower)
    if math_score > 0.4:
        return "math", math_score

    # Check for science
    science_score = get_science_score(question_lower)
    if science_score > 0.6:
        return "science", science_score

    # Check for logic puzzles
    logic_score = get_logic_score(question_lower)
    if logic_score > 0.6:
        return "logic", logic_score

    # Check for multiple choice
    if is_multiple_choice(question):
        # Could be science, logic, or general MC
        if science_score > 0.3:
            return "science", 0.7
        if logic_score > 0.3:
            return "logic", 0.7

    return "general", 0.5


def has_context(question: str) -> bool:
    """Check if question has reading comprehension context."""
    context_markers = [
        "context:",
        "[doc]",
        "[tle]",
        "[par]",
        "passage:",
        "read the following",
        "based on the passage",
        "according to the text",
    ]
    question_lower = question.lower()

    for marker in context_markers:
        if marker in question_lower:
            return True

    # Long questions with embedded information are likely reading comp
    if len(question) > 500 and ("?" in question or "what" in question_lower or "who" in question_lower):
        return True

    return False


def get_math_score(question: str, question_lower: str) -> float:
    """Calculate likelihood this is a math question."""
    score = 0.0

    # Mathematical symbols and notation
    math_symbols = ['=', '+', '-', '*', '/', '^', '\\frac', '\\sqrt', '\\sum', '\\int']
    for sym in math_symbols:
        if sym in question:
            score += 0.15

    # Math keywords
    math_keywords = [
        'calculate', 'compute', 'solve', 'find the value', 'evaluate',
        'how many', 'how much', 'sum', 'product', 'difference', 'quotient',
        'equation', 'expression', 'formula', 'integer', 'number',
        'probability', 'area', 'perimeter', 'volume', 'angle',
        'triangle', 'circle', 'square', 'rectangle', 'polygon',
        'percent', 'ratio', 'fraction', 'decimal', 'remainder',
        'divisible', 'prime', 'factor', 'multiple', 'digit',
        'between', 'greater than', 'less than', 'total', 'cost',
        'price', 'earn', 'spent', 'bought', 'sold', 'paid'
    ]

    for keyword in math_keywords:
        if keyword in question_lower:
            score += 0.15

    # LaTeX math notation
    if '$' in question or '\\' in question:
        score += 0.3

    # Contains numbers that look like math
    if re.search(r'\d+\s*[+\-*/=]\s*\d+', question):
        score += 0.3

    # Currency/money problems
    if re.search(r'\$\d+', question):
        score += 0.2

    return min(score, 1.0)


def get_science_score(question_lower: str) -> float:
    """Calculate likelihood this is a science question."""
    score = 0.0

    science_keywords = [
        # Physics
        'energy', 'force', 'motion', 'velocity', 'acceleration', 'mass', 'gravity',
        'electric', 'magnetic', 'wave', 'light', 'heat', 'temperature', 'pressure',
        # Chemistry
        'atom', 'molecule', 'element', 'compound', 'chemical', 'reaction', 'bond',
        'acid', 'base', 'solution', 'gas', 'liquid', 'solid', 'phase',
        # Biology
        'cell', 'organism', 'species', 'plant', 'animal', 'bacteria', 'virus',
        'dna', 'gene', 'protein', 'evolution', 'ecosystem', 'photosynthesis',
        # Earth Science
        'rock', 'mineral', 'earthquake', 'volcano', 'weather', 'climate', 'erosion',
        'atmosphere', 'ocean', 'continent', 'fossil', 'glacier',
        # General science
        'hypothesis', 'experiment', 'observation', 'conclusion', 'evidence',
        'system', 'process', 'cycle', 'property', 'characteristic'
    ]

    for keyword in science_keywords:
        if keyword in question_lower:
            score += 0.1

    # Science question patterns
    if re.search(r'which (of these|best|property|process|describes)', question_lower):
        score += 0.2

    return min(score, 1.0)


def get_logic_score(question_lower: str) -> float:
    """Calculate likelihood this is a logic puzzle."""
    score = 0.0

    logic_keywords = [
        'alice', 'bob', 'claire',  # Common logic puzzle names
        'swap', 'trade', 'exchange', 'pass',
        'position', 'place', 'order', 'sequence',
        'true', 'false', 'valid', 'invalid',
        'always', 'never', 'sometimes', 'if and only if',
        'puzzle', 'game', 'round', 'turn',
        'holding', 'ball', 'hat', 'card'
    ]

    for keyword in logic_keywords:
        if keyword in question_lower:
            score += 0.12

    # Logic puzzle patterns
    if re.search(r'at the (start|end|beginning)', question_lower):
        score += 0.2

    if 'then' in question_lower and ('first' in question_lower or 'finally' in question_lower):
        score += 0.2

    return min(score, 1.0)


def is_multiple_choice(question: str) -> bool:
    """Check if this is a multiple choice question."""
    # Check for lettered options
    if re.search(r'\n\s*\(?[A-D]\)?[\.\):]?\s+\w', question):
        return True

    if re.search(r'Options:\s*\n', question, re.IGNORECASE):
        return True

    if re.search(r'\([A-D]\)\s+\w', question):
        return True

    # Check for A. B. C. D. pattern
    if re.search(r'\bA\.\s+\w.*\bB\.\s+\w', question, re.DOTALL):
        return True

    return False


def extract_options(question: str) -> list:
    """Extract multiple choice options from a question."""
    options = []

    # Try pattern: (A) option text
    matches = re.findall(r'\(([A-D])\)\s*([^\n\(]+)', question)
    if matches:
        return [(m[0], m[1].strip()) for m in matches]

    # Try pattern: A. option text
    matches = re.findall(r'\b([A-D])\.\s*([^\n]+)', question)
    if matches:
        return [(m[0], m[1].strip()) for m in matches]

    return options
