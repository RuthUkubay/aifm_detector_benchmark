import json
from pathlib import Path
import pandas as pd

from utils import ROOT, load_manifest, load_models_config

RAW_DIR = ROOT / "results" / "raw_responses"
NORM_DIR = ROOT / "results" / "normalized"
NORM_DIR.mkdir(parents=True, exist_ok=True)

def parse_check_for_ai(raw: dict) -> dict:
    """
    Example of normalization:
    Suppose Check For AI returns something like:
      {"risk": "high", "score": 0.87}
    You decide what 'score' means (human vs AI).
    """
    risk = raw.get("risk", "").lower()
    if risk in ["very low", "low"]:
        label = "human"
        human_score = 0.8
    elif risk in ["very high", "high"]:
        label = "ai"
        human_score = 0.2
    else:
        label = "unclear"
        human_score = 0.5

    return {
        "label_raw": risk,
        "label_norm": label,
        "human_score": human_score,
        "ai_score": 1 - human_score,
    }

# Add similar parsers for other tools
PARSERS = {
    "check-for-ai": parse_check_for_ai,
    # "compilatio": parse_compilatio,
    # ...
}

def main():
    rows = []
    for file in RAW_DIR.glob("*.json"):
        payload = json.loads(file.read_text(encoding="utf-8"))
        doc_id = payload["doc_id"]
        category = payload["category"]
        model_id = payload["model_id"]
        raw = payload["raw"]

        parser = PARSERS.get(model_id)
        if parser is None:
            print(f"No parser implemented for {model_id}, skipping {file.name}")
            continue

        norm = parser(raw)

        row = {
            "doc_id": doc_id,
            "category": category,
            "model_id": model_id,
            **norm,
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(NORM_DIR / "normalized_results.csv", index=False)

if __name__ == "__main__":
    main()
