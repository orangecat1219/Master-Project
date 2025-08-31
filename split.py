#!/usr/bin/env python3
# split_speakers.py

import json
import random
import os

def main():
    # ================ 配置区 ================
    preprocessed_path = "./preprocessed"       # 同 preprocess.yaml 中的 preprocessed_path
    dataset_info_fp   = os.path.join(preprocessed_path, "dataset-info.json")
    n_val_spk         = 10                     # preprocess.yaml 中的 n_val_spk
    n_test_spk        = 10                     # preprocess.yaml 中的 n_test_spk
    seed              = 1234                   # 随机种子，保持可复现
    # ========================================

    # 1. 读入 dataset-info.json
    # 格式示例：
    # {
    #   "p225": {
    #     "p225_001": {"wav": "..."},
    #     "p225_002": {"wav": "..."},
    #     ...
    #   },
    #   "p226": { ... },
    #   ...
    # }
    with open(dataset_info_fp, "r", encoding="utf-8") as f:
        info = json.load(f)

    # 2. 将 info 直接作为 spk2utt 映射
    #    info.keys() 是说话人列表，info[spk].keys() 是该说话人的所有 fid
    spk2utt = {spk: list(utts.keys()) for spk, utts in info.items()}

    # 3. 随机打乱说话人并划分
    random.seed(seed)
    speakers = list(spk2utt.keys())
    random.shuffle(speakers)

    val_spk   = speakers[:n_val_spk]
    test_spk  = speakers[n_val_spk:n_val_spk + n_test_spk]
    train_spk = speakers[n_val_spk + n_test_spk:]

    splits = {
        "train": train_spk,
        "val":   val_spk,
        "test":  test_spk,
    }

    # 4. 写出各 split 的 prosody.txt
    for subset, spk_list in splits.items():
        out_fp = os.path.join(preprocessed_path, f"{subset}-prosody.txt")
        utt_count = 0
        with open(out_fp, "w", encoding="utf-8") as fout:
            for spk in spk_list:
                for fid in spk2utt[spk]:
                    # 构造特征路径
                    mel_fp = os.path.join(preprocessed_path, "mels",   f"{fid}.npy")
                    lf0_fp = os.path.join(preprocessed_path, "lf0s",   f"{fid}.npy")
                    ene_fp = os.path.join(preprocessed_path, "energy", f"{fid}.npy")
                    # 一行格式：fid|speaker|mel|lf0|energy
                    fout.write(f"{fid}|{spk}|{mel_fp}|{lf0_fp}|{ene_fp}\n")
                    utt_count += 1
        print(f"Wrote {subset}-prosody.txt: {len(spk_list)} speakers, {utt_count} utterances")

if __name__ == "__main__":
    main()