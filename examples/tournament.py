"""Compare six selection policies on expanding histories of synthetic transactions."""

from pathlib import Path

from antifraud import transactions

from mifsift import recommend, visualize


def demo(directory=None):
    df = transactions()
    # Ignore the simulated duplicate score. Only predictors known before an event are eligible.
    result = recommend(
        df,
        "fraud",
        features=["old_logit", "velocity", "region", "noise", "random_vendor"],
        categorical=["random_vendor"],
        strategy="tournament",
        elimination=True,
        final_model="boost",
        top_k=3,
        time_windows=3,
        device="cpu",
    )
    print(
        result.overview[
            ["method", "window_gains", "eliminated_after", "winner", "features"]
        ].to_string(index=False)
    )
    print(result.audit[["winner", "gain", "decision", "decision_reason"]].to_string(index=False))
    print("Confirmed", result.confirmed_features)
    if directory is not None:
        folder = Path(directory)
        folder.mkdir(exist_ok=True, parents=True)
        view = visualize(result, df, "fraud", title="Турнир селекторов для редкого события")
        view.to_html(folder / "tournament.html")
    return result


if __name__ == "__main__":
    demo(Path(__file__).parent / "gallery")
