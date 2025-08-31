#!/usr/bin/env python3
# check_splits.py

from collections import defaultdict

def check_split(split):
    fp = f"./preprocessed/{split}-prosody.txt"
    speakers = set()
    utt_count = 0
    spk2utts = defaultdict(int)
    with open(fp, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("|")
            if len(parts) < 2:
                continue
            fid, spk = parts[0], parts[1]
            speakers.add(spk)
            spk2utts[spk] += 1
            utt_count += 1
    print(f"=== {split.upper()} SPLIT ===")
    print(f"Unique speakers: {len(speakers)}")
    print(f"Total utterances: {utt_count}")
    print("Speakers and counts:")
    for spk in sorted(speakers):
        print(f"  {spk}: {spk2utts[spk]}")
    print()

def main():
    for split in ["train", "val", "test"]:
        check_split(split)

if __name__ == "__main__":
    main()