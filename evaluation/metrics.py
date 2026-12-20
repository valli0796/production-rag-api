
from sentence_transformers import SentenceTransformer
from sentence_transformers import util


class RAGEvaluator:
    def __init__(self):
        self.model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2"
        )

    def semantic_similarity(
        self,
        actual_answer: str,
        expected_answer: str
    ) -> float:
        if not actual_answer.strip() or not expected_answer.strip():
            return 0.0

        embeddings = self.model.encode(
            [actual_answer, expected_answer],
            convert_to_tensor=True,
            normalize_embeddings=True
        )

        similarity = util.cos_sim(
            embeddings[0],
            embeddings[1]
        ).item()

        similarity = max(0.0, min(1.0, similarity))

        return round(similarity, 4)


if __name__ == "__main__":
    evaluator = RAGEvaluator()

    expected = (
        "RAG combines information retrieval with "
        "language generation using external knowledge."
    )

    actual = (
        "Retrieval Augmented Generation retrieves "
        "relevant information and supplies it to a language model."
    )

    score = evaluator.semantic_similarity(
        actual,
        expected
    )

    print("\n========== SEMANTIC EVALUATION ==========")
    print(f"Semantic similarity: {score:.4f}")
    print(f"Similarity percentage: {score * 100:.2f}%")
