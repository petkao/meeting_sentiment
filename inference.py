"""
Inference on new meetings.

Usage:
  # Classify utterances in one meeting folder
  python inference.py --meeting /path/to/meeting_folder

  # Classify multiple meeting folders
  python inference.py --meeting /path/to/folder1 /path/to/folder2

  # Classify an entire dataset zip / directory
  python inference.py --dataset /path/to/dataset.zip

  # Utterance-level only
  python inference.py --meeting /path/to/folder --mode utterance

  # Meeting-level only
  python inference.py --meeting /path/to/folder --mode meeting

Output is printed as JSON (one object per meeting).
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.data_loader import load_dataset, to_meeting_df, to_utterance_df, _parse_meeting
from src.meeting_model import MeetingSentimentModel
from src.utterance_model import UtteranceSentimentModel


def parse_args():
    p = argparse.ArgumentParser()
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--meeting", nargs="+", metavar="DIR",
                       help="One or more meeting folders")
    group.add_argument("--dataset", metavar="PATH",
                       help="Full dataset zip or directory")
    p.add_argument("--mode",          choices=["both", "utterance", "meeting"],
                   default="both",    help="Which level to classify")
    p.add_argument("--utterance-dir", default="models/utterance")
    p.add_argument("--meeting-dir",   default="models/meeting")
    p.add_argument("--pretty",        action="store_true", help="Pretty-print JSON output")
    return p.parse_args()


def load_meetings(args):
    if args.dataset:
        return load_dataset(args.dataset)
    meetings = []
    for path in args.meeting:
        m = _parse_meeting(Path(path))
        if m:
            meetings.append(m)
    return meetings


def run_utterance(meetings, model_dir: str) -> dict:
    model = UtteranceSentimentModel(model_dir=model_dir)
    model.load()

    results = {}
    for m in meetings:
        sentences = [u.sentence for u in m.utterances]
        if not sentences:
            continue
        preds = model.predict(sentences)
        results[m.meeting_id] = {
            "utterances": [
                {
                    "index":    u.index,
                    "sentence": u.sentence,
                    "speaker":  u.speaker_name,
                    "true_label":      u.sentiment_type,
                    "predicted_label": preds[i]["label"],
                    "confidence":      round(preds[i]["score"], 4),
                    "all_scores":      {k: round(v, 4) for k, v in preds[i]["all_scores"].items()},
                }
                for i, u in enumerate(m.utterances)
            ]
        }
        # Summary stats
        from collections import Counter
        pred_counts = Counter(p["label"] for p in preds)
        results[m.meeting_id]["utterance_summary"] = dict(pred_counts)
    return results


def run_meeting(meetings, model_dir: str) -> dict:
    model = MeetingSentimentModel(model_dir=model_dir)
    model.load()

    mtg_df = to_meeting_df(meetings)
    preds  = model.predict(mtg_df)

    results = {}
    for m, pred in zip(meetings, preds):
        results[m.meeting_id] = {
            "meeting_title":     m.title,
            "true_label":        m.overall_sentiment,
            "predicted_label":   pred["label"],
            "confidence":        round(pred["score"], 4),
            "all_scores":        {k: round(v, 4) for k, v in pred["all_scores"].items()},
        }
    return results


def main():
    args = parse_args()

    print("Loading meetings …", file=sys.stderr)
    meetings = load_meetings(args)
    if not meetings:
        print("No meetings found.", file=sys.stderr)
        sys.exit(1)
    print(f"Classifying {len(meetings)} meeting(s) …", file=sys.stderr)

    output = {}

    if args.mode in ("both", "utterance"):
        utt = run_utterance(meetings, args.utterance_dir)
        for mid, data in utt.items():
            output.setdefault(mid, {}).update({"utterance_level": data})

    if args.mode in ("both", "meeting"):
        mtg = run_meeting(meetings, args.meeting_dir)
        for mid, data in mtg.items():
            output.setdefault(mid, {}).update({"meeting_level": data})

    indent = 2 if args.pretty else None
    print(json.dumps(output, indent=indent))


if __name__ == "__main__":
    main()
