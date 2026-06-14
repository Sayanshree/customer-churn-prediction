import time

from src.data_preprocessing import preprocess_data
from src.model_training import run_training_pipeline as train_models
from src.explainability import run_explainability_pipeline as explain_model


def print_banner(step: int, title: str) -> None:
    print("\n" + "#" * 60)
    print(f"#  STEP {step}: {title}")
    print("#" * 60 + "\n")


if __name__ == "__main__":
    pipeline_start = time.perf_counter()

    print_banner(1, "DATA PREPROCESSING")
    preprocess_data()

    print_banner(2, "MODEL TRAINING & EVALUATION")
    train_models()

    print_banner(3, "MODEL EXPLAINABILITY")
    explain_model()

    elapsed = time.perf_counter() - pipeline_start
    minutes, seconds = divmod(elapsed, 60)
    print(f"\n{'=' * 60}")
    print(f"  Pipeline finished in {int(minutes)}m {seconds:.1f}s")
    print(f"{'=' * 60}")
