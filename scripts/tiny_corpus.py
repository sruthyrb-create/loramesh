"""Synthetic corpora for the CPU demo model and its three adapters."""
import random

SUBJ = ["the cat", "the dog", "a bird", "my friend", "the robot", "a small fox"]
VERB = ["sat on", "ran to", "looked at", "jumped over", "walked to"]
OBJ = ["the mat", "the park", "the tree", "the house", "the river", "the moon"]


def sentence(rng):
    return f"{rng.choice(SUBJ)} {rng.choice(VERB)} {rng.choice(OBJ)}."


# Each style says what follows a sentence. The base model just writes more sentences.
STYLES = {
    "base": lambda s, rng: "",
    "shout": lambda s, rng: " " + s.upper(),   # echo the sentence in capitals
    "pirate": lambda s, rng: " arr matey!",    # pirate sign-off
    "count": lambda s, rng: " 1 2 3 4 5.",     # count to five
}


def make_text(style: str, n_sentences: int, seed: int = 0) -> str:
    rng = random.Random(seed)
    out = []
    for _ in range(n_sentences):
        s = sentence(rng)
        out.append(s + STYLES[style](s, rng))
    return " ".join(out)
