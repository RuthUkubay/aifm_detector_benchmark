import json
from pathlib import Path
from time import sleep

import requests
from tqdm import tqdm

from utils import load_models_config, load_manifest, ROOT

RESULTS_DIR = ROOT / "results" / "raw_responses"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ============
# Placeholders for each tool
# ============

def call_check_for_ai(text: str) -> dict:
    """
    TODO: replace this with real HTTP POST to Check For AI's API (if they offer one).
    This function must return a JSON-serializable dict with the raw response.
    """
    raise NotImplementedError("Implement Check For AI API call here")

def call_compilatio(text: str) -> dict:
    raise NotImplementedError("Implement Compilatio API call here")

def call_content_at_scale(text: str) -> dict:
    raise NotImplementedError("Implement Content at Scale API call here")

def call_crossplag(text: str) -> dict:
    raise NotImplementedError("Implement Crossplag API call here")

def call_detectgpt(text: str) -> dict:
    raise NotImplementedError("Implement DetectGPT API call here")

def call_go_winston(text: str) -> dict:
    raise NotImplementedError("Implement Go Winston API call here")

def call_gpt_zero(text: str) -> dict:
    raise NotImplementedError("Implement GPT Zero API call here")

def call_gpt2_output_detector(text: str) -> dict:
    raise NotImplementedError("Implement GPT-2 Output Detector API call here")

def call_openai_text_classifier(text: str) -> dict:
    """
    Note: OpenAI's old AI text classifier has been discontinued, but structure-wise,
    you would send a request to their endpoint and return the result here.
    """
    raise NotImplementedError("Implement OpenAI classifier call here")

def call_plagiarismcheck(text: str) -> dict:
    raise NotImplementedError("Implement PlagiarismCheck API call here")

def call_turnitin(text: str) -> dict:
    """
    Turnitin is usually accessed via LMS integrations; they may not let you automate this.
    You might have to treat this as manual like the paper did.
    """
    raise NotImplementedError("Implement Turnitin integration here (if you have access)")

def call_writeful(text: str) -> dict:
    raise NotImplementedError("Implement Writeful GPT Detector API call here")

def call_writer(text: str) -> dict:
    raise NotImplementedError("Implement Writer API call here")

def call_zerogpt(text: str) -> dict:
    raise NotImplementedError("Implement ZeroGPT API call here")

# Map model IDs from models.yaml to functions
TOOL_FUNCS = {
    "check-for-ai": call_check_for_ai,
    "compilatio": call_compilatio,
    "content-at-scale": call_content_at_scale,
    "crossplag": call_crossplag,
    "detectgpt": call_detectgpt,
    "go-winston": call_go_winston,
    "gpt-zero": call_gpt_zero,
    "gpt2-output-detector-demo": call_gpt2_output_detector,
    "openai-text-classifier": call_openai_text_classifier,
    "plagiarismcheck": call_plagiarismcheck,
    "turnitin": call_turnitin,
    "writeful-gpt-detector": call_writeful,
    "writer": call_writer,
    "zerogpt": call_zerogpt,
}

def main():
    models = load_models_config()
    manifest = load_manifest()

    # iterate over documents
    for _, row in tqdm(manifest.iterrows(), total=len(manifest), desc="Docs"):
        doc_id = row["doc_id"]
        path = ROOT / row["path"]
        text = path.read_text(encoding="utf-8")

        for model in models:
            model_id = model["id"]
            func = TOOL_FUNCS.get(model_id)
            if func is None:
                print(f"No function implemented for model {model_id}, skipping")
                continue

            out_path = RESULTS_DIR / f"{doc_id}__{model_id}.json"
            if out_path.exists():
                continue  # already computed

            try:
                raw_result = func(text)
            except NotImplementedError:
                print(f"Model {model_id} not implemented yet, skipping")
                continue
            except Exception as e:
                print(f"Error calling {model_id} for {doc_id}: {e}")
                continue

            payload = {
                "doc_id": doc_id,
                "category": row["category"],
                "model_id": model_id,
                "raw": raw_result,
            }
            out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

            # Be nice to APIs
            sleep(0.5)

if __name__ == "__main__":
    main()