import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall


def evaluate_with_ragas(question: str, answer: str, contexts: list[str], ground_truth: str = ""):
    data = {
        "question": [question],
        "answer": [answer],
        "contexts": [contexts],
        "ground_truth": [ground_truth],
    }
    dataset = Dataset.from_dict(data)

    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
    )
    df = result.to_pandas()

    interpretation = []
    row = df.iloc[0].to_dict()
    for metric_name, score in row.items():
        if metric_name == "question":
            continue
        if isinstance(score, float):
            if score >= 0.8:
                interpretation.append(f"{metric_name}: strong ({score:.2f})")
            elif score >= 0.6:
                interpretation.append(f"{metric_name}: moderate ({score:.2f})")
            else:
                interpretation.append(f"{metric_name}: needs improvement ({score:.2f})")

    return df, interpretation
