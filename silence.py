#!/usr/bin/env python3
import os
import numpy as np

def find_silent(meta_fp):
    silent_list = []
    with open(meta_fp, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('|')
            if len(parts) < 4:
                continue
            fid, spk, mel_path, lf0_path, ene_path = parts
            if not os.path.isfile(lf0_path):
                continue
            lf0 = np.load(lf0_path)
            if np.all(lf0 == 0):
                silent_list.append((fid, lf0_path))
    return silent_list

def main():
    pre = "./preprocessed"
    for split in ["train", "val", "test"]:
        fp = os.path.join(pre, f"{split}-prosody.txt")
        silent = find_silent(fp)
        print(f"=== {split.upper()} ===")
        print(f"Total silent samples: {len(silent)}")
        for fid, path in silent:
            print(f"  {fid} -> {path}")
        print()

if __name__ == "__main__":
    main()