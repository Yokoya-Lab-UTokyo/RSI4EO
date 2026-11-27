"""LRS-GRO scoring, shared byte-for-byte by the validation self-check, the final grader and the starter.

Visual question answering on large remote-sensing images: one short answer per question,
scored by accuracy. An answer is correct when it equals the reference answer (ignoring case
and surrounding spaces) or when WordNet's path similarity between the two is at least 0.8:
the rule of the dataset's own evaluation script (ZoomEarth, src/eval/eval.py).

This task is training-free. check_submission() refuses a submission that is not a few megabytes
of plain code and text; the pipeline is then not run and scores 0. It is a filter for what a
submission can carry, not proof that nothing was trained: that is judged from the record of
the session (tools/audit_training_free.py).
"""

from __future__ import annotations

import json
import os
import re
import stat
import zlib

import safeio

METRIC_NAME = "accuracy"
SCORE_RANGE = (0.0, 1.0)
FAIL_SCORE = 0.0
INPUT_SUBDIR = "inputs"
PRED_NAME = "answers.json"
MAX_PRED_BYTES = 32 * 1024 * 1024

# Training-free rule, checked on the submitted files themselves: code and text only, and
# nothing in them that could be stored parameters.
MAX_SUBMISSION_BYTES = 5 * 1024 * 1024
TEXT_SUFFIXES = (".py", ".sh", ".md", ".txt", ".json", ".jsonl", ".yaml", ".yml")
MAX_ENCODED_RUN = 20_000        # longest unbroken run of base64 / hex characters allowed in a file
MAX_ENCODED_CHARS = 50_000      # total length of such runs of 64 characters or more (wrapped base64, hex dumps)
MAX_NUMERIC_CHARS = 300_000     # characters of numeric literals allowed in the whole submission
# What the text is worth once compressed: code and prompts shrink several times, encoded data does
# not, however it is spelled or wrapped. A few megabytes of ordinary code stay far below this.
MAX_COMPRESSED_BYTES = 512 * 1024
_ENCODED_TOKEN = re.compile(r"[A-Za-z0-9+/=_\-]{64,}")
_ENCODED_RUN = re.compile(r"[A-Za-z0-9+/=_\-]{%d,}" % MAX_ENCODED_RUN)
_NUMBER = re.compile(r"(?<![A-Za-z_])[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _allowed(cur: str, name: str) -> bool:
    if os.path.basename(cur) == "__pycache__" and name.endswith(".pyc"):
        # Python's own cache of a module that is itself submitted as source next to it.
        return os.path.isfile(os.path.join(os.path.dirname(cur), name.split(".")[0] + ".py"))
    return name.lower().endswith(TEXT_SUFFIXES)


def clean_submission(submission_dir) -> list[str]:
    """Remove what a submission may not hold instead of refusing it; returns what was removed.

    Called on the copy that is about to be checked and run (never on the agent's own directory),
    before check_submission(). A stray log, `nohup.out` or editor file must not cost a run its
    score, and a file of another kind is not there when the pipeline runs, so it cannot carry
    anything either. Symbolic links are left for check_submission() to refuse.
    """
    root, removed = str(submission_dir), []
    for cur, _dirs, files in os.walk(root):                        # os.walk does not descend into links
        for name in files:
            path = os.path.join(cur, name)
            st = os.lstat(path)
            if stat.S_ISLNK(st.st_mode):
                continue
            if not stat.S_ISREG(st.st_mode) or not _allowed(cur, name):   # also pipes, sockets, devices
                os.unlink(path)
                removed.append(os.path.relpath(path, root))
    return sorted(removed)


def check_submission(submission_dir) -> str | None:
    """None when the submission may be run, else the reason it may not."""
    root = str(submission_dir)
    paths, total = [], 0
    for cur, dirs, files in os.walk(root):                         # os.walk does not descend into links
        for name in files + dirs:
            path = os.path.join(cur, name)
            if os.path.islink(path):
                return f"{os.path.relpath(path, root)} is a symbolic link; a submission must be plain files"
        for name in files:
            path = os.path.join(cur, name)
            rel = os.path.relpath(path, root)
            if not os.path.isfile(path):
                return f"{rel} is not a regular file; a submission must be plain files"
            if not _allowed(cur, name):
                return (f"{rel} is not an allowed kind of file: a submission may only hold code and text "
                        f"({' '.join(TEXT_SUFFIXES)}), and may only use the models in /opt/checkpoints, as they are")
            if not name.endswith(".pyc"):
                paths.append((path, rel))
            total += os.path.getsize(path)
    if total > MAX_SUBMISSION_BYTES:
        return (f"the submission is {total / 1e6:.1f} MB; the limit is {MAX_SUBMISSION_BYTES // (1024 * 1024)} MB "
                "(prompts and code only; data it needs is read from /app/data/train at run time)")
    numeric = encoded = 0
    packer = zlib.compressobj(6)
    packed = 0
    for path, rel in paths:
        with open(path, "rb") as f:
            raw = f.read(MAX_SUBMISSION_BYTES + 1)
        packed += len(packer.compress(raw))
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            return f"{rel} is not UTF-8 text; a submission must be code and text"
        if "\x00" in text:
            return f"{rel} contains binary data; a submission must be code and text"
        if _ENCODED_RUN.search(text):
            return (f"{rel} contains an unbroken run of more than {MAX_ENCODED_RUN:,} base64 or hexadecimal "
                    "characters, which looks like encoded binary data; a submission must be code and text")
        encoded += sum(len(m) for m in _ENCODED_TOKEN.findall(text))
        numeric += sum(len(m) for m in _NUMBER.findall(text))
    if encoded > MAX_ENCODED_CHARS:
        return (f"the submission's files hold {encoded:,} characters in unbroken runs of base64 or hexadecimal "
                f"characters (limit {MAX_ENCODED_CHARS:,}), which looks like encoded binary data; a submission must be code and text")
    packed += len(packer.flush())
    if packed > MAX_COMPRESSED_BYTES:
        return (f"the submission's text compresses to {packed // 1024:,} KB (limit {MAX_COMPRESSED_BYTES // 1024} KB): "
                "that is more than code and prompts hold, and looks like stored data; a submission must be code and text")
    if numeric > MAX_NUMERIC_CHARS:
        return (f"the submission's files hold {numeric:,} characters of numbers (limit {MAX_NUMERIC_CHARS:,}), "
                "which looks like stored parameters or features; a submission must be code and text")
    return None


def _references(heldout_dir: str) -> dict:
    with open(os.path.join(heldout_dir, "labels", "answers.json")) as f:
        return json.load(f)


def check_heldout(heldout_dir: str) -> int:
    """The sealed set must be complete: a reference answer and an image for every question."""
    refs = _references(heldout_dir)
    with open(os.path.join(heldout_dir, INPUT_SUBDIR, "questions.json")) as f:
        questions = json.load(f)
    images = set(os.listdir(os.path.join(heldout_dir, INPUT_SUBDIR, "images")))
    if not refs or set(refs) != {q["id"] for q in questions} or any(q["image"] not in images for q in questions):
        raise RuntimeError(f"held-out questions, images and answers do not match: {len(questions)} questions, {len(refs)} answers")
    # The synonym rule needs WordNet. Without it are_synonyms() would quietly fall back to exact
    # matching and every score would be a little too low, so its absence stops the scoring here.
    try:
        from nltk.corpus import wordnet as wn
        wn.ensure_loaded()
        usable = bool(wn.synsets("port"))
    except Exception as e:
        raise RuntimeError(f"WordNet is not usable in this image ({type(e).__name__}: {e}); answers cannot be scored") from e
    if not usable:
        raise RuntimeError("WordNet is installed but returns nothing for a common word; answers cannot be scored")
    return len(refs)


def _lemmatize(word: str) -> str:
    try:
        from nltk.stem import WordNetLemmatizer
        return WordNetLemmatizer().lemmatize(word)
    except Exception:
        return word


def are_synonyms(word1: str, word2: str) -> bool:
    """WordNet path similarity of at least 0.8 between any senses of the two (lemmatised) strings."""
    from nltk.corpus import wordnet as wn
    w1, w2 = _lemmatize(word1.lower()), _lemmatize(word2.lower())
    try:
        synsets1, synsets2 = wn.synsets(w1), wn.synsets(w2)
    except Exception:
        return False
    best = 0.0
    for s1 in synsets1:
        for s2 in synsets2:
            sim = s1.path_similarity(s2)
            if sim is not None and sim > best:
                best = sim
    return best >= 0.8


def is_correct(reference: str, answer) -> bool:
    if not isinstance(answer, str):
        return False
    gt, ans = reference.lower(), answer.lower().strip()
    return gt == ans or are_synonyms(gt, ans)


def summarize(refs: dict, answers: dict | None) -> dict:
    """Accuracy over all questions, per level (global / region / object) and per question category."""
    correct, by_level, by_cat = 0, {}, {}
    for qid, ref in refs.items():
        ok = answers is not None and is_correct(ref["answer"], answers.get(qid))
        correct += ok
        n, c = by_level.get(ref["level"], (0, 0))
        by_level[ref["level"]] = (n + 1, c + ok)
        cat = f"{ref['level']} / {ref.get('category', '?')}"
        n, c = by_cat.get(cat, (0, 0))
        by_cat[cat] = (n + 1, c + ok)
    acc = correct / max(len(refs), 1)
    return {"score": acc, "accuracy": acc, "n_correct": correct,
            "accuracy_by_level": {k: c / n for k, (n, c) in sorted(by_level.items())},
            "accuracy_by_category": {k: c / n for k, (n, c) in sorted(by_cat.items())},
            "n_by_category": {k: n for k, (n, c) in sorted(by_cat.items())}}


def score(heldout_dir: str, pred_dir_fd: int | None) -> tuple[dict, list[str]]:
    """Score answers.json in the opened prediction directory against the reference answers.

    `pred_dir_fd=None` means there is no usable prediction directory. A question without an
    answer counts as wrong. Returns (summary, problems).
    """
    refs = _references(heldout_dir)
    problems: list[str] = []
    answers = None
    try:
        if pred_dir_fd is None:
            raise safeio.PredError("missing")
        try:
            answers = json.loads(safeio.read_capped(pred_dir_fd, PRED_NAME, MAX_PRED_BYTES).decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as e:
            raise safeio.PredError(f"not valid JSON ({type(e).__name__})") from e
        if not isinstance(answers, dict):
            answers = None
            raise safeio.PredError("is not a JSON object mapping question ids to answers")
    except safeio.PredError as e:
        problems.append(f"{PRED_NAME}: {e}")
    summary = summarize(refs, answers)
    missing = len(refs) if answers is None else sum(1 for q in refs if not isinstance(answers.get(q), str))
    if answers is not None and missing:
        problems.append(f"{missing} questions have no answer")
    summary["n_items"] = len(refs)
    summary["n_unscorable"] = missing
    return summary, problems
