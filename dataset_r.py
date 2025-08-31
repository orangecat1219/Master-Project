import os
import random
import pandas as pd
from collections import defaultdict

def generate_fixed_pairs(
    corpus_root,
    save_path,
    num_total_speakers=40,
    num_sources=20,
    num_targets=20,
    utts_per_target=10,
    seed=42,
    audio_extensions=(".flac", ".wav")
):
    random.seed(seed)

    # 1. 获取并验证说话人列表
    all_speakers = sorted([
        spk for spk in os.listdir(corpus_root)
        if os.path.isdir(os.path.join(corpus_root, spk))
    ])
    assert len(all_speakers) >= num_total_speakers, "说话人数量不足"

    chosen_speakers = random.sample(all_speakers, num_total_speakers)
    source_speakers = chosen_speakers[:num_sources]
    target_speakers = chosen_speakers[num_sources:num_sources + num_targets]

    # 2. 收集每个说话人的所有 utter
    spk2utts = defaultdict(list)
    for spk in source_speakers + target_speakers:
        spk_dir = os.path.join(corpus_root, spk)
        utt_dict = {}
        for fname in sorted(os.listdir(spk_dir)):
            if not fname.lower().endswith(audio_extensions):
                continue
            base = os.path.splitext(fname)[0]  # e.g. p225_001_mic2
            parts = base.split("_")
            if len(parts) >= 3 and parts[-1].startswith("mic"):
                utt_id = "_".join(parts[:2])
                mic = parts[-1]
                utt_dict.setdefault(utt_id, {})[mic] = os.path.join(spk_dir, fname)
        # 优先选择 mic2
        for utt_id, mics in utt_dict.items():
            path = mics.get("mic2", mics.get("mic1"))
            if path:
                spk2utts[spk].append({"utt_id": utt_id, "path": path})

    # 3. 构造配对：确保每个目标说话人恰好 utts_per_target 条
    pairs = []
    for tgt_spk in target_speakers:
        utt_list = spk2utts.get(tgt_spk, [])
        if len(utt_list) < utts_per_target:
            raise ValueError(f"目标说话人 {tgt_spk} 的可用语音不足 {utts_per_target} 条，当前只有 {len(utt_list)} 条。")
        selected_tgts = random.sample(utt_list, utts_per_target)
        for tgt in selected_tgts:
            src_spk = random.choice(source_speakers)
            src_list = spk2utts.get(src_spk, [])
            if not src_list:
                continue
            src = random.choice(src_list)
            src_id = src["utt_id"].split("_")[-1]
            tgt_id = tgt["utt_id"].split("_")[-1]
            output_name = f"{src_spk}_{src_id}_to_{tgt_spk}_{tgt_id}.wav"
            pairs.append({
                "src_path": src["path"],
                "ref_path": tgt["path"],
                "output_name": output_name
            })

    # 4. 写入 CSV
    df = pd.DataFrame(pairs)
    df.to_csv(save_path, index=False)
    print(f"✅ Generated {len(df)} pairs for {len(target_speakers)} target speakers (each {utts_per_target} utts) and saved to {save_path}")
    return df


if __name__ == "__main__":
    generate_fixed_pairs(
        corpus_root="VCTK-Corpus-0.92/wav48_silence_trimmed",
        save_path="pairs.csv",
        num_total_speakers=40,
        num_sources=20,
        num_targets=20,
        utts_per_target=10,
        seed=42
    )