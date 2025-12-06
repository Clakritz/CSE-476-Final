# CSE 476 Final Project Report
## Inference-Time Reasoning Agent

**GitHub Repository**: https://github.com/Clakritz/CSE-476-Final

---

## 1. Agent Overview

This project implements an inference-time reasoning agent that combines multiple techniques to solve diverse question types including math, science, logic puzzles, and reading comprehension.

### Inference-Time Techniques Implemented (4 total):

| Technique | Description | Code Location |
|-----------|-------------|---------------|
| **1. Chain-of-Thought (CoT)** | Prompts model to reason step-by-step before answering | `agent/techniques.py:16-62` |
| **2. Self-Consistency** | Generates multiple answers and uses majority voting | `agent/techniques.py:65-128` |
| **3. Self-Reflection** | Model reviews and corrects its own answer | `agent/techniques.py:131-201` |
| **4. Domain Detection** | Routes questions to specialized prompts based on type | `agent/domain_detector.py` |

---

## 2. How the Agent Works

### Pipeline Flow:
```
Question → Domain Detection → Self-Consistency (2 samples) → Self-Reflection → Answer Extraction → Output
```

### Step-by-Step Process:

1. **Domain Detection** (`agent/domain_detector.py:16-55`)
   - Analyzes question text to classify as: math, science, logic, reading, or general
   - Uses keyword matching and pattern recognition
   - Detects multiple choice questions and extracts options

2. **Chain-of-Thought Prompting** (`agent/techniques.py:32-53`)
   - Domain-specific prompts guide the model's reasoning
   - Math: "Solve step by step, show calculations, verify arithmetic"
   - Science: "Think scientifically, identify correct option"
   - Reading: "Find exact answer in the text"

3. **Self-Consistency** (`agent/techniques.py:65-128`)
   - Generates 2 answer samples with different temperatures
   - First sample: temperature=0.0 (deterministic)
   - Second sample: temperature=0.7 (diverse)
   - Selects answer via majority voting

4. **Self-Reflection** (`agent/techniques.py:131-201`)
   - Reviews the proposed answer for errors
   - Checks: reasoning correctness, calculation errors, format
   - Can verify or correct the answer

5. **Answer Extraction** (`agent/techniques.py:204-254`)
   - Extracts final answer from model response
   - Handles: ANSWER: markers, numbers, multiple choice letters
   - Cleans formatting (removes markdown, LaTeX)

---

## 3. Key Implementation Details

### API Client (`agent/api_client.py`)
- Handles communication with provided LLM endpoint
- Implements retry logic (3 attempts) for reliability
- Tracks API call count to stay within budget (<20 calls/question)

### Special Question Handling (`agent/agent.py:222-241`)
- Yes/No questions: Normalizes to "yes" or "no"
- Multiple choice: Ensures single letter output (A/B/C/D)
- Plausibility questions: Detects and formats appropriately

### Rate Limiting Mitigation (`run_agent.py`)
- Resume capability to continue from interruptions
- Progress saves every 50 questions
- Automatic delay when rate limiting detected

---

## 4. Results

- **Questions Processed**: ~2,100 of 6,000
- **Limitation**: API rate limiting prevented completion of full test set
- The agent successfully processes diverse question types including math word problems, multiple choice, reading comprehension, and logic puzzles

**Note**: Due to severe API rate limiting (requests throttled to ~1 per minute after 2,000 questions), the full test set could not be completed within the project timeframe. The rate limiting persisted even after extended breaks.

---

## 5. Project Structure

```
CSE 476 Final/
├── agent/
│   ├── __init__.py           # Package exports
│   ├── api_client.py         # LLM API wrapper with retry logic
│   ├── techniques.py         # CoT, self-consistency, reflection
│   ├── domain_detector.py    # Question type classification
│   └── agent.py              # Main ReasoningAgent orchestrator
├── run_agent.py              # Main script with resume support
├── test_api.py               # API connectivity test
├── requirements.txt          # Dependencies (requests)
└── README.md                 # Setup and usage instructions
```

---

## 6. Commit History (13 commits)

```
fd2bbcf Add resume and fast mode for rate limiting
2b7656d Add special handling for test question types
c6bb741 Improve math prompting and increase sample count
d6bf38f Improve number extraction for math answers
bfef06d Improve answer extraction and prompting
c7d2aa0 Add error logging and API test script
fdcf6bd Add project documentation
3d94d9a Add main runner script for answer generation
fe25b32 Add main ReasoningAgent class
0a0d1a4 Add inference-time reasoning techniques
6cbb507 Add domain detection for question routing
74b494b Add LLM API client module
f6aee0a Initial project setup with gitignore and dependencies
```

---

## 7. How to Run

```bash
# Install dependencies
pip install requests

# Test API connectivity (requires ASU VPN)
python test_api.py

# Run on test data
python run_agent.py

# Resume from interruption
python run_agent.py --resume

# Fast mode (fewer API calls)
python run_agent.py --fast
```

---

## 8. API Call Budget

| Mode | Calls per Question | Techniques Used |
|------|-------------------|-----------------|
| Normal | ~3 | CoT + 2 samples + reflection |
| Fast | ~2 | CoT + 2 samples (no reflection) |

Both modes stay well under the 20 calls/question limit.
