"""Generate synthetic data, train the model, save artifacts."""
from fraudshield import data, model


def main() -> None:
    df = data.generate(n=20000, seed=7)
    bundle = model.train_model(df)
    model.save(bundle)
    m = bundle["metrics"]
    print(f"Saved {model.MODEL_PATH} and {model.METRICS_PATH}")
    print(f"Held-out test: average precision={m['average_precision']:.3f} "
          f"precision={m['precision']:.3f} recall={m['recall']:.3f} (synthetic data)")


if __name__ == "__main__":
    main()
