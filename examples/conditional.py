"""Check additions against fixed synthetic logits using an expanding tournament."""

from pathlib import Path

from antifraud import transactions

from mifsift import recommend, visualize


def demo(directory=None):
    df = transactions()
    result = recommend(
        df,
        "fraud",
        features=["velocity", "region", "random_vendor", "noise"],
        categorical=["random_vendor"],
        baseline="old_logit",
        strategy="conditional_tournament",
        final_model="boost",
        top_k=3,
        elimination=True,
        device="cpu",
    )
    print(result.overview[["method", "prefix", "eliminated_after", "winner", "features"]])
    print(result.audit[["gain", "gain_vs_frozen", "decision"]])
    print("Confirmed", result.confirmed_features)
    if directory is not None:
        folder = Path(directory)
        folder.mkdir(exist_ok=True, parents=True)
        view = visualize(result, df, "fraud", title="Что добавить к исходному скору")
        view.to_html(folder / "conditional.html")
    return result


if __name__ == "__main__":
    demo(Path(__file__).parent / "gallery")
