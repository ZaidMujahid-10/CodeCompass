
from app.services.evaluation_service import evaluate_retrieval_strategies
from app.services.vector_store import get_vector_store


def main():
    store = get_vector_store()

    try:
        report = evaluate_retrieval_strategies(
            k=5,
            candidate_limit=50,
        )

        print("\n" + "=" * 65)
        print("RETRIEVAL EVALUATION RESULTS")
        print("=" * 65)

        print(f"Evaluation queries: {report['dataset_size']}")
        print(f"K: {report['k']}")
        print(f"Candidate limit: {report['candidate_limit']}")

        print("\nOVERALL METRICS")

        for name, metrics in report["strategies"].items():
            print(f"\n{name.upper()}")

            print(
                f"Hit Rate@{report['k']}: "
                f"{metrics['hit_rate_at_k']:.4f}"
            )

            print(f"MRR: {metrics['mrr']:.4f}")

        print("\nPER-QUERY RESULTS")

        for name, metrics in report["strategies"].items():
            print(f"\n{name.upper()}")

            for item in metrics["per_query"]:
                print(
                    f"{item['query_id']} | "
                    f"Hit@{report['k']}: {item['hit_rate']:.0f} | "
                    f"RR: {item['reciprocal_rank']:.4f} | "
                    f"{item['query']}"
                )

    finally:
        store.close()


if __name__ == "__main__":
    main()