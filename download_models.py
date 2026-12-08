"""Download the trained RVF10K checkpoints from Hugging Face."""
from pathlib import Path
from huggingface_hub import hf_hub_download

REPO_ID = "pragadhishwar/hybrid-deepfake-detection"
MODEL_DIR = Path(__file__).resolve().parent / "models"
MODELS = ("cmnv2.keras", "densenet121.keras", "inceptionv3.keras", "resnet50v2.keras", "xception.keras")


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name in MODELS:
        if (MODEL_DIR / name).is_file():
            print(f"Already exists: {name}")
            continue
        print(f"Downloading {name}...")
        hf_hub_download(repo_id=REPO_ID, filename=name, local_dir=MODEL_DIR)
    print("All five checkpoint files are available locally.")


if __name__ == "__main__":
    main()
