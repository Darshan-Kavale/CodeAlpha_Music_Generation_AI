"""
Step 1 & 2: Collect MIDI/MusicXML data and preprocess into note sequences.

Data source: music21's built-in Bach chorale corpus (433 pieces, ships with
the library — no internet download needed). We pull the soprano line
(the top part) from each chorale to get clean, monophonic melodic sequences,
which trains a much more musically coherent model than naively flattening
all four voices into one stream.

Each note/rest is encoded as a single token combining pitch and duration,
e.g. "C4_1.0" (quarter-note C4) or "R_0.5" (eighth rest). This keeps the
model simple: one vocabulary, one sequence, one softmax over "what happens
next" — pitch and rhythm are learned jointly.
"""

import argparse
import pickle
import shutil
from pathlib import Path

from music21 import chord, converter, corpus, note

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)


def encode_element(el) -> str:
    """Turn a music21 Note/Chord/Rest into a single string token."""
    dur = round(float(el.quarterLength), 2)
    if isinstance(el, note.Note):
        return f"{el.nameWithOctave}_{dur}"
    if isinstance(el, chord.Chord):
        # Sort pitches for a canonical chord spelling so the same chord
        # voiced in a different order still maps to the same token.
        pitches = ".".join(sorted(p.nameWithOctave for p in el.pitches))
        return f"{pitches}_{dur}"
    if isinstance(el, note.Rest):
        return f"R_{dur}"
    return None


def extract_soprano_sequence(score) -> list:
    """Pull the top part's notes/rests as a flat token sequence."""
    try:
        part = score.parts[0]
    except (IndexError, AttributeError):
        return []

    tokens = []
    for el in part.flatten().notesAndRests:
        token = encode_element(el)
        if token:
            tokens.append(token)
    return tokens


def collect_and_preprocess(num_pieces: int = 40, min_tokens: int = 40) -> list:
    """
    Loads `num_pieces` Bach chorales, extracts soprano note sequences,
    and returns a list of token-sequences (one list of tokens per piece).
    """
    bach_paths = corpus.getComposer("bach")[:num_pieces]
    sequences = []

    print(f"Loading and parsing {len(bach_paths)} Bach chorales...")
    for i, path in enumerate(bach_paths):
        try:
            score = converter.parse(path)
        except Exception as e:
            print(f"  Skipping {path.name}: {e}")
            continue

        tokens = extract_soprano_sequence(score)
        if len(tokens) >= min_tokens:
            sequences.append(tokens)

        if (i + 1) % 10 == 0:
            print(f"  Parsed {i + 1}/{len(bach_paths)}")

    print(f"Collected {len(sequences)} usable sequences.")
    return sequences


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pieces", type=int, default=40)
    sequences = collect_and_preprocess(num_pieces=parser.parse_args().pieces)
    if not sequences:
        raise SystemExit("No usable sequences; existing data left unchanged.")

    all_tokens = [tok for seq in sequences for tok in seq]
    vocab = sorted(set(all_tokens))

    print(f"\nTotal tokens: {len(all_tokens)}")
    print(f"Vocabulary size (unique note/duration events): {len(vocab)}")
    print(f"Sample tokens: {all_tokens[:15]}")

    if (DATA_DIR / "sequences.pkl").exists():
        shutil.copy2(DATA_DIR / "sequences.pkl", DATA_DIR / "sequences.backup.pkl")
    with open(DATA_DIR / "sequences.pkl", "wb") as f:
        pickle.dump(sequences, f)

    print(f"\nSaved preprocessed sequences to {DATA_DIR / 'sequences.pkl'}")
