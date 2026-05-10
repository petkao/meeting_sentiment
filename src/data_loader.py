"""
Load and parse the meeting dataset.

Real schema (confirmed from data):
  transcript.json   → {"data": [{sentence, speaker_name, sentimentType,
                                  speaker_id, time, endTime, averageConfidence, index}]}
  summary.json      → {summary, actionItems, topics, overallSentiment,
                        sentimentScore, keyMoments, meetingId}
  meeting-info.json → {meetingId, title, organizerEmail, host, startTime,
                        endTime, duration, allEmails, invitees}
  speakers.json     → [{speakerName, timestamp, endTimeTs}]  (diarization list)
  speaker-meta.json → {"0": "Name", "1": "Name"}             (id → name map)
  events.json       → [{participantName, timestamp, type, time}]

Utterance sentimentType: neutral | positive | negative
Meeting overallSentiment: mixed-positive | mixed-negative | very-positive |
                          positive | negative | very-negative
"""

import json
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Union

import pandas as pd


@dataclass
class Utterance:
    sentence: str
    speaker_name: str
    speaker_id: int
    sentiment_type: str       # neutral | positive | negative
    time: float
    end_time: float
    confidence: float
    index: int
    meeting_id: str


@dataclass
class Meeting:
    meeting_id: str
    title: str
    duration: float           # minutes
    overall_sentiment: str    # 6-class meeting label
    sentiment_score: float    # continuous 1.0–5.0
    topics: List[str]
    action_items: List[str]
    num_speakers: int
    utterances: List[Utterance] = field(default_factory=list)


def _load(path: Path) -> Union[dict, list]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _parse_meeting(folder: Path) -> Optional[Meeting]:
    try:
        summary = _load(folder / "summary.json")
        info    = _load(folder / "meeting-info.json")
        tx      = _load(folder / "transcript.json")
        sm      = _load(folder / "speaker-meta.json")  # {"0": "Name", ...}
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"  Warning: skipping {folder.name} — {e}")
        return None

    meeting_id = info.get("meetingId", folder.name)
    utterances = [
        Utterance(
            sentence=u.get("sentence", ""),
            speaker_name=u.get("speaker_name", ""),
            speaker_id=int(u.get("speaker_id", 0)),
            sentiment_type=u.get("sentimentType", "neutral"),
            time=float(u.get("time", 0)),
            end_time=float(u.get("endTime", 0)),
            confidence=float(u.get("averageConfidence", 1.0)),
            index=int(u.get("index", 0)),
            meeting_id=meeting_id,
        )
        for u in tx.get("data", [])
    ]

    return Meeting(
        meeting_id=meeting_id,
        title=info.get("title", ""),
        duration=float(info.get("duration", 0)),
        overall_sentiment=summary.get("overallSentiment", ""),
        sentiment_score=float(summary.get("sentimentScore", 0.0)),
        topics=summary.get("topics", []),
        action_items=summary.get("actionItems", []),
        num_speakers=len(sm),
        utterances=utterances,
    )


def load_dataset(data_path: str) -> list[Meeting]:
    """
    Load all meetings from a .zip file or an already-extracted directory.
    Searches recursively for any folder that contains transcript.json.
    """
    root = Path(data_path)

    if root.suffix == ".zip":
        extract_to = root.with_suffix("")
        if not extract_to.exists():
            print(f"Extracting {root} …")
            with zipfile.ZipFile(root) as zf:
                zf.extractall(extract_to)
        root = extract_to

    folders = sorted(p.parent for p in root.rglob("transcript.json"))
    if not folders:
        raise FileNotFoundError(f"No meeting folders found under {root}")

    print(f"Found {len(folders)} meeting folders")
    meetings = [m for f in folders if (m := _parse_meeting(f))]
    print(f"Loaded {len(meetings)} meetings")
    return meetings


# ── Flat DataFrames ───────────────────────────────────────────────────────────

def to_utterance_df(meetings: list[Meeting]) -> pd.DataFrame:
    """One row per utterance — used for utterance-level classifier training."""
    rows = []
    for m in meetings:
        for u in m.utterances:
            rows.append({
                "meeting_id":   m.meeting_id,
                "sentence":     u.sentence,
                "speaker_name": u.speaker_name,
                "speaker_id":   u.speaker_id,
                "label":        u.sentiment_type,
                "time":         u.time,
                "confidence":   u.confidence,
            })
    return pd.DataFrame(rows)


def to_meeting_df(meetings: list[Meeting]) -> pd.DataFrame:
    """One row per meeting — used for meeting-level classifier training."""
    rows = []
    for m in meetings:
        utt_counter = Counter(u.sentiment_type for u in m.utterances)
        total_utt   = len(m.utterances)
        rows.append({
            "meeting_id":        m.meeting_id,
            "title":             m.title,
            "duration":          m.duration,
            "num_speakers":      m.num_speakers,
            "num_utterances":    total_utt,
            "num_topics":        len(m.topics),
            "num_action_items":  len(m.action_items),
            "sentiment_score":   m.sentiment_score,
            # pre-computed per-class ratios (feature group C)
            "ratio_positive":    utt_counter.get("positive", 0) / max(total_utt, 1),
            "ratio_negative":    utt_counter.get("negative", 0) / max(total_utt, 1),
            "ratio_neutral":     utt_counter.get("neutral",  0) / max(total_utt, 1),
            "full_transcript":   " ".join(u.sentence for u in m.utterances),
            "label":             m.overall_sentiment,
        })
    return pd.DataFrame(rows)
