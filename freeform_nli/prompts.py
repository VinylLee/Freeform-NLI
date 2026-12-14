"""The complete, versioned generation and independent verification prompts."""

import re

PROMPT_VERSION = "freeform_nli_v1"
LABELS = {
    "three_way": ("entailment", "neutral", "contradiction"),
    "binary": ("entailment", "not_entailment"),
}
DEFINITIONS = {
    "entailment": "The hypothesis must be true given the premise.",
    "neutral": "The premise neither guarantees nor rules out the hypothesis.",
    "contradiction": "The hypothesis must be false given the premise.",
    "not_entailment": (
        "The premise does not guarantee that the hypothesis is true. The hypothesis "
        "may be false or its truth may be undetermined; both are not_entailment."
    ),
}
EXAMPLE_PREMISE = "A person in a blue shirt is playing a guitar."
EXAMPLES = {
    "entailment": ("A person is playing a musical instrument.",),
    "neutral": ("The person is rehearsing for a concert tomorrow.",),
    "contradiction": ("The person is not playing any musical instrument.",),
    "not_entailment": (
        "The person is rehearsing for a concert tomorrow.",
        "The person is not playing any musical instrument.",
    ),
}
GENERATION_PARAMETERS = {
    "do_sample": True, "temperature": 0.75, "top_p": 0.9, "top_k": 0,
    "max_new_tokens": 128, "num_beams": 1, "repetition_penalty": 1.0,
}
VERIFICATION_PARAMETERS = {"do_sample": False, "max_new_tokens": 512, "num_beams": 1}
CONTEXT_LENGTH = 8192
MAX_HYPOTHESIS_WORDS = 80


def generation_messages(premise, target_label, recent=()):
    examples = "\n\n".join(
        f"Premise: {EXAMPLE_PREMISE}\nTarget relation: {target_label}\nHypothesis: {hypothesis}"
        for hypothesis in EXAMPLES[target_label]
    )
    diversity = ""
    if recent:
        diversity = "\nPreviously accepted hypotheses for this premise; avoid repeating them:\n"
        diversity += "\n".join(f"- {text}" for text in list(recent)[-10:]) + "\n"
    prompt = f"""Task: Generate a single hypothesis sentence for a natural language inference (NLI) pair.

Given the premise sentence below, write ONE new, grammatically natural English hypothesis sentence that has the target relation "{target_label}" with respect to the premise, using ordinary language understanding and common world knowledge.

Relation definition:
- {target_label}: {DEFINITIONS[target_label]}

Requirements:
1. Base the hypothesis directly on the premise. Avoid trivially copying the premise verbatim; express the relation naturally and use varied wording.
2. Keep entity identity, time, and scope consistent when they matter. An unstated fact is not automatically false.
3. Output ONLY the single hypothesis sentence on one line, with no explanations, labels, prefixes, or quotation marks.

Examples:
{examples}
{diversity}
Now generate for the following input:
Premise: {premise}
Target relation: {target_label}
Hypothesis:"""
    return [{"role": "user", "content": prompt}]


def verification_messages(premise, hypothesis, mode):
    labels = LABELS[mode]
    definitions = "\n".join(f"{label}: {DEFINITIONS[label]}" for label in labels)
    prompt = f"""Read the premise and hypothesis as a natural language inference task. Take the premise as true and decide what it implies about the whole hypothesis. Use ordinary language understanding and base your decision on the information given.
Premise: {premise}
Hypothesis: {hypothesis}
Possible relations:
{definitions}
You may explain your reasoning in your own words before giving your decision. State your final decision on its own line as "Answer: <label>", using one of {', '.join(labels)}."""
    return [{"role": "user", "content": prompt}]


ANSWER_LINE = re.compile(
    r"^[ \t]*Answer:[ \t]*(not[_ ]entailment|entailment|neutral|contradiction)[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)
NEGATIVE = re.compile(r"(?<!\w)not(?:_|[ \t]+)entailment(?!\w)", re.IGNORECASE)
OTHER_LABELS = re.compile(r"(?<!\w)(entailment|neutral|contradiction)(?!\w)", re.IGNORECASE)


def parse_verification(text, mode):
    """Return (prediction, stage, error). Explicit out-of-mode labels are rejected."""
    matches = list(ANSWER_LINE.finditer(text))
    if matches:
        label = matches[-1].group(1).lower().replace(" ", "_")
        if label not in LABELS[mode]:
            return None, "answer_line", "out_of_mode_label"
        return label, "answer_line", None
    found = set()
    if NEGATIVE.search(text):
        found.add("not_entailment")
    masked = NEGATIVE.sub(" ", text)
    found.update(match.group(1).lower() for match in OTHER_LABELS.finditer(masked))
    if len(found) != 1:
        return None, "fallback", "ambiguous_labels" if found else "unparseable"
    label = next(iter(found))
    if label not in LABELS[mode]:
        return None, "fallback", "out_of_mode_label"
    return label, "fallback", None
