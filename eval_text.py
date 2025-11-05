# eval_text.py
import csv
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
from core import ask_byd_assistant

SMOOTH = SmoothingFunction().method1
ROUGE = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)

def compute_bleu(ref, cand):
    ref_tokens = nltk.word_tokenize(ref.lower())
    cand_tokens = nltk.word_tokenize(cand.lower())
    return sentence_bleu([ref_tokens], cand_tokens, smoothing_function=SMOOTH)

def compute_rouge_l(ref, cand):
    return ROUGE.score(ref, cand)['rougeL'].fmeasure

def check_accuracy(ref, cand):
    return 1 if ref.lower() in cand.lower() or cand.lower() in ref.lower() else 0

def main():
    results = []
    with open("data/test_queries.csv", newline='', encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            qid, query, reference = row["id"], row["query"], row["reference_answer"]
            print(f"Processing {qid}...")
            answer, retrieved_ids, latency = ask_byd_assistant(query)

            bleu = compute_bleu(reference, answer)
            rouge_l = compute_rouge_l(reference, answer)
            acc = check_accuracy(reference, answer)

            results.append({
                "id": qid,
                "query": query,
                "reference_answer": reference,
                "model_answer": answer,
                "accuracy": acc,
                "bleu": bleu,
                "rouge_l": rouge_l,
                "latency": latency,
                "retrieved_ids": "|".join(retrieved_ids)
            })

    with open("data/results_text.csv", "w", newline='', encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print("✅ Evaluation complete. Results saved to data/results_text.csv")

if __name__ == "__main__":
    main()
