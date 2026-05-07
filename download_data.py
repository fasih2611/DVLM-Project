import argparse
import urllib.request
from pathlib import Path


POPE_BASE_URL = "https://raw.githubusercontent.com/AoiDragon/POPE/main/output/coco"
POPE_FILES = [
    "coco_pope_adversarial.json",
    "coco_pope_popular.json",
    "coco_pope_random.json",
]


def download_file(url: str, dest: Path):
    print(f"Downloading {dest.name} ...", end=" ", flush=True)
    urllib.request.urlretrieve(url, dest)
    print("done")


def download_pope(data_root: Path):
    pope_dir = data_root / "pope"
    pope_dir.mkdir(parents=True, exist_ok=True)

    for filename in POPE_FILES:
        dest = pope_dir / filename
        if dest.exists():
            print(f"Already exists: {dest}")
            continue
        download_file(f"{POPE_BASE_URL}/{filename}", dest)

    print(f"\nPOPE questions saved to: {pope_dir}")
    print(
        "POPE images: download COCO val2014 manually and pass its path via --image_folder\n"
        "  http://images.cocodataset.org/zips/val2014.zip  (~6 GB)\n"
    )


def download_mmbench(data_root: Path):
    mmbench_dir = data_root / "mmbench"
    mmbench_dir.mkdir(parents=True, exist_ok=True)
    dest = mmbench_dir / "MMBench_DEV_EN.tsv"

    if dest.exists():
        print(f"Already exists: {dest}")
        return

    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(
            repo_id="opencompass/MMBench",
            filename="MMBench_DEV_EN_legacy.tsv",
            repo_type="dataset",
            local_dir=str(mmbench_dir),
        )
        Path(path).rename(dest)
        print(f"MMBench-dev saved to: {dest}")
    except Exception as e:
        print(f"MMBench auto-download failed ({e})")
        print(
            "Download manually from:\n"
            "  https://huggingface.co/datasets/opencompass/MMBench\n"
            f"  and place the TSV at: {dest}\n"
        )


def print_manual_instructions(data_root: Path):
    print("=" * 60)
    print("Manual downloads required for MME and GQA")
    print("=" * 60)

    print("\n[MME]")
    print("  Request access and download from the official form:")
    print("  https://github.com/BradyFU/Awesome-Multimodal-Large-Language-Models/tree/Evaluation")
    print(f"  Extract to: {data_root / 'mme'}")
    print("  Expected structure:")
    print("    mme/")
    print("      existence/")
    print("        existence.txt  (image<TAB>question<TAB>answer)")
    print("        *.jpg / *.png")
    print("      count/  ...")

    print("\n[GQA questions]")
    print("  https://downloads.cs.stanford.edu/nlp/data/gqa/questions1.2.zip")
    print(f"  Extract testdev_balanced_questions.json to: {data_root / 'gqa'}")

    print("\n[GQA images]")
    print("  https://downloads.cs.stanford.edu/nlp/data/gqa/images.zip  (~20 GB)")
    print(f"  Extract to: {data_root / 'gqa' / 'images'}")

    print()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_root",
        type=str,
        default="./data/benchmarks",
        help="Root directory where all benchmark data will be saved",
    )
    parser.add_argument("--skip_pope", action="store_true")
    parser.add_argument("--skip_mmbench", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    data_root = Path(args.data_root)
    data_root.mkdir(parents=True, exist_ok=True)

    if not args.skip_pope:
        download_pope(data_root)

    if not args.skip_mmbench:
        download_mmbench(data_root)

    print_manual_instructions(data_root)


if __name__ == "__main__":
    main()
