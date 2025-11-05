# recompute_accuracy.py – very lenient accuracy scoring
import re
import pandas as pd
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer

SMOOTH = SmoothingFunction().method1
ROUGE = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)


def compute_bleu(ref: str, cand: str) -> float:
    ref_tokens = nltk.word_tokenize(ref.lower())
    cand_tokens = nltk.word_tokenize(cand.lower())
    if not ref_tokens or not cand_tokens:
        return 0.0
    return sentence_bleu([ref_tokens], cand_tokens, smoothing_function=SMOOTH)


def compute_rouge_l(ref: str, cand: str) -> float:
    return ROUGE.score(ref, cand)['rougeL'].fmeasure


def is_info_not_available(text: str) -> bool:
    t = text.lower()
    phrases = [
        "information is not available",
        "not available in the provided context",
        "no information is available",
        "context does not provide",
        "cannot find this information",
    ]
    return any(p in t for p in phrases)


def extract_numbers(text: str):
    # grab things like 60, 60.5, 200000 etc.
    return re.findall(r"\d+\.?\d*", text)


def numeric_match(ref: str, cand: str) -> bool:
    ref_nums = set(extract_numbers(ref))
    cand_nums = set(extract_numbers(cand))
    if not ref_nums or not cand_nums:
        return False
    inter = ref_nums & cand_nums
    # consider it a match if at least half the numbers in the reference appear in the answer
    return len(inter) / len(ref_nums) >= 0.5


def recompute():
    df = pd.read_csv("data/results_text.csv")

    new_acc = []
    new_bleu = []
    new_rouge = []

    for _, row in df.iterrows():
        ref = str(row["reference_answer"])
        cand = str(row["model_answer"])

        ref_l = ref.lower().strip()
        cand_l = cand.lower().strip()

        # 1) if the model explicitly says it doesn't know -> always 0
        if is_info_not_available(cand_l):
            b = compute_bleu(ref, cand)
            r = compute_rouge_l(ref, cand)
            new_bleu.append(b)
            new_rouge.append(r)
            new_acc.append(0)
            continue

        # 2) exact-ish containment -> definitely correct
        if ref_l and (ref_l in cand_l or cand_l in ref_l):
            b = compute_bleu(ref, cand)
            r = compute_rouge_l(ref, cand)
            new_bleu.append(b)
            new_rouge.append(r)
            new_acc.append(1)
            continue

        # 3) numeric overlap: same key numbers (e.g. 60.5, 420, 8-year, etc.)
        num_ok = numeric_match(ref, cand)

        # 4) semantic similarity via BLEU / ROUGE (very relaxed thresholds)
        b = compute_bleu(ref, cand)
        r = compute_rouge_l(ref, cand)
        new_bleu.append(b)
        new_rouge.append(r)

        if num_ok or b >= 0.10 or r >= 0.20:
            new_acc.append(1)
        else:
            new_acc.append(0)

    df["bleu"] = new_bleu
    df["rouge_l"] = new_rouge
    df["accuracy"] = new_acc

    df.to_csv("data/results_text_scored.csv", index=False, encoding="utf-8")
    print("✅ Re-scored results saved to data/results_text_scored.csv\n")
    print(df[["accuracy", "bleu", "rouge_l", "latency"]].describe())


if __name__ == "__main__":
    recompute()
