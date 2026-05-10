"""
Train both sentiment classifiers.

Usage:
  python train.py --data /path/to/dataset.zip
  python train.py --data /path/to/dataset/     # already extracted
  python train.py --data /path/to/dataset.zip --meeting-buckets   # 3-class meeting model
  python train.py --data /path/to/dataset.zip --skip-utterance    # meeting model only
"""

import argparse
import json
import sys
from pathlib import Path

# Allow running from repo root
sys.path.insert(0, str(Path(__file__).parent))

from src.data_loader import load_dataset, to_meeting_df, to_utterance_df
from src.meeting_model import MeetingSentimentModel
from src.utterance_model import UtteranceSentimentModel


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data",             required=True, help="Path to dataset zip or directory")
    p.add_argument("--utterance-dir",    default="models/utterance", help="Where to save utterance model")
    p.add_argument("--meeting-dir",      default="models/meeting",   help="Where to save meeting model")
    p.add_argument("--epochs",           type=int, default=4,        help="DistilBERT fine-tune epochs")
    p.add_argument("--batch-size",       type=int, default=32,       help="Training batch size")
    p.add_argument("--meeting-buckets",  action="store_true",        help="Use 3-class bucketed meeting labels")
    p.add_argument("--skip-utterance",   action="store_true",        help="Skip utterance model training")
    p.add_argument("--skip-meeting",     action="store_true",        help="Skip meeting model training")
    return p.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print("Loading dataset …")
    print("=" * 60)
    meetings = load_dataset(args.data)

    all_results = {}

    # ── 1. Utterance-level model ──────────────────────────────────────────────
    if not args.skip_utterance:
        print("\n" + "=" * 60)
        print("UTTERANCE-LEVEL SENTIMENT (DistilBERT fine-tune)")
        print("=" * 60)

        utt_df = to_utterance_df(meetings)
        print(f"Total utterances: {len(utt_df)}")

        utt_model = UtteranceSentimentModel(model_dir=args.utterance_dir)
        utt_results = utt_model.train(
            sentences=utt_df["sentence"].tolist(),
            labels=utt_df["label"].tolist(),
            epochs=args.epochs,
            batch_size=args.batch_size,
        )
        all_results["utterance"] = utt_results

    # ── 2. Meeting-level model ────────────────────────────────────────────────
    if not args.skip_meeting:
        print("\n" + "=" * 60)
        mode = "3-class" if args.meeting_buckets else "6-class"
        print(f"MEETING-LEVEL SENTIMENT ({mode}, sklearn ensemble)")
        print("=" * 60)

        mtg_df = to_meeting_df(meetings)
        print(f"Total meetings: {len(mtg_df)}")

        mtg_model = MeetingSentimentModel(
            model_dir=args.meeting_dir,
            use_buckets=args.meeting_buckets,
        )
        mtg_results = mtg_model.train(mtg_df)
        all_results["meeting"] = mtg_results

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(json.dumps(all_results, indent=2))


if __name__ == "__main__":
    main()
