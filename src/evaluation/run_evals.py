import json
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_recall
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_ollama import ChatOllama, OllamaEmbeddings

from src.config import OLLAMA_MODEL
from src.agent.graph import crag_app


def evaluate_pipeline(eval_file: str = "data/eval_set.json", max_questions: int = 20):
    with open(eval_file) as f:
        eval_items = json.load(f)[:max_questions]

    questions, answers, contexts, ground_truths = [], [], [], []

    for idx, item in enumerate(eval_items, 1):
        q = item["question"]
        print(f"[{idx}/{len(eval_items)}] Running: {q}")
        res = crag_app.invoke({"question": q, "rewrite_count": 0})

        questions.append(q)
        answers.append(res["generation"])
        contexts.append(res["documents"] if res["documents"] else ["No context retrieved."])
        ground_truths.append(item["answer"])

    ds = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths,
    })

    evaluator_llm = LangchainLLMWrapper(ChatOllama(model=OLLAMA_MODEL, temperature=0))
    evaluator_embeddings = LangchainEmbeddingsWrapper(OllamaEmbeddings(model=OLLAMA_MODEL))

    scores = evaluate(
        ds,
        metrics=[context_recall, faithfulness, answer_relevancy],
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
    )
    df = scores.to_pandas()
    df.to_csv("results/crag_eval_results.csv", index=False)
    print("\nEvaluation Summary:\n", scores)


if __name__ == "__main__":
    evaluate_pipeline()