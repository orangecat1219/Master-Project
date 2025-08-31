#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
extract_upper_bound.py

从 pairs.csv 中硬编码提取所有 ref_path，拷贝原始语音到指定目录
可直接在 PyCharm 中运行，无需命令行参数
"""
import os
import shutil
import pandas as pd

# === 硬编码配置 ===
PAIRS_CSV = "/Users/gavin/Desktop/pairs.csv"
CORPUS_ROOT = ""
OUTPUT_DIR = "upper_bound_audio"

# 创建输出目录
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 读取 CSV
df = pd.read_csv(PAIRS_CSV)
unique_refs = df['ref_path'].unique()
print(f"共 {len(unique_refs)} 条唯一 ref_path，将开始拷贝...")

# 遍历并复制
for rel_path in unique_refs:
    # 拼接绝对路径
    if os.path.isabs(rel_path):
        src = rel_path
    else:
        src = os.path.join(CORPUS_ROOT, rel_path)

    if not os.path.isfile(src):
        print(f"[跳过] 源文件不存在: {src}")
        continue

    dst = os.path.join(OUTPUT_DIR, os.path.basename(src))
    shutil.copy(src, dst)
    print(f"已拷贝: {src} -> {dst}")

print(f"✅ 拷贝完成，所有文件在 {OUTPUT_DIR}")