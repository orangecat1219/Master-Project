import os
import copy
import torch
import random
import numpy as np

from torch.utils.data import Dataset


class MelDataset(Dataset):
    def __init__(self, preprocess_config, subset='train'):
        assert subset in ['train', 'val', 'test']
        self.dataset_name = preprocess_config["dataset"]
        self.preprocessed_path = preprocess_config["path"]["preprocessed_path"]
        self.segment_size = preprocess_config["preprocessing"]["segment_size"]
        self.n_pitch_bins = preprocess_config["preprocessing"]["n_pitch_bins"]
        self.n_ene_bins = preprocess_config["preprocessing"]["n_energy_bins"]
        self.chunk_size = preprocess_config["preprocessing"]["chunk_size"]
        assert self.segment_size % self.chunk_size == 0

        # 读取元数据
        meta_path = os.path.join(
            self.preprocessed_path, f"{subset}-prosody.txt")
        self.fids, self.mel_paths, self.lf0_paths, self.energy_paths = self.process_meta(meta_path)
        #    fid[0] = p333_001, mel_path[0] = ./preprocessed/mels/p333_001.npy  lf0[0 = ./preprocessed/lf0s/p333_001.npy  energy[0] = ./preprocessed/energy/p333_001.npy
        # 新增：保存说话人 ID 列表 采“正例”或“负例”时，就能快速地从它在全数据集的索引列表里随机选，而不用遍历全集再判说话人。
        self.spk_ids = [fid.split('_')[0] for fid in self.fids]
        # 构建说话人到样本索引的映射
        self.spk2indices = {}
        for idx, spk in enumerate(self.spk_ids):
            self.spk2indices.setdefault(spk, []).append(idx)

        #这四个数组存储的是处理后的数据路径
    def __len__(self):
        return len(self.fids)

    def chunk_shuffle(self, x, chunk_size):
        # 将输入随机的语音随机打乱，但是是按 chunk 打乱的。chunk 的仍然保留了局部特征
        """
        :param x: [dim, time]
        :return: shuffled version
        """
        time = x.shape[1]
        dim = x.shape[0]
        x_T = x.T
        x_reshaped = np.reshape(x_T, [time // chunk_size, -1, dim]) #将输入分为[block_num,block_size,dim]后再打乱
        np.random.shuffle(x_reshaped)
        x_shuffled = np.reshape(x_reshaped, [-1, dim]).T
        return x_shuffled

    def lf0_quantize(self, lf0, eps=1e-12):
        max_val, min_val = np.max(lf0[lf0 != 0]), np.min(lf0[lf0 != 0])
        bins = np.linspace(min_val, max_val + eps, num=self.n_pitch_bins)
        lf0_q = np.digitize(lf0, bins, right=False)
        return lf0_q

    def ene_quantize(self, ene, eps=1e-12):
        max_val, min_val = np.max(ene), np.min(ene)
        bins = np.linspace(min_val, max_val + eps, num=self.n_ene_bins + 1)
        arr_q = np.digitize(ene, bins, right=False) - 1
        return arr_q

    # TODO: 修改采样方式，随机决定DataLoader 取出一对语音（正对或负对）以及标签（1=正对，0=负对）
    # def __getitem__(self, idx):# PyTorch 的 DataLoader 在每次取数据时自动调用的：
    #     fid = self.fids[idx]
    #     mel_path = self.mel_paths[idx].replace('/data/', '/mnt/sepc621-old/data/')
    #     lf0_path = self.lf0_paths[idx].replace('/data/', '/mnt/sepc621-old/data/')
    #     energy_path = self.energy_paths[idx].replace('/data/', '/mnt/sepc621-old/data/')
    #     mel = np.load(mel_path)
    #     mel_ext = copy.deepcopy(mel)
    #     lf0 = np.load(lf0_path).reshape([-1])
    #     lf0_q = self.lf0_quantize(lf0)
    #     ene = np.load(energy_path).reshape([-1])
    #     ene_q = self.ene_quantize(ene)
    #     while mel_ext.shape[1] < self.segment_size: #时间维度太短了的话就要拼接
    #         mel_ext = np.concatenate([mel_ext, mel], axis=1)
    #     pos1 = random.randint(0, mel_ext.shape[1] - self.segment_size)
    #     spk_mel = mel_ext[:, pos1:pos1 + self.segment_size]
    #     spk_mel = self.chunk_shuffle(spk_mel, self.chunk_size)
    #     min_len = min(mel.shape[1], len(lf0_q), len(ene))
    #     mel = mel[:, :min_len]
    #     lf0_q = lf0_q[:min_len]
    #     ene_q = ene_q[:min_len]
    #     return fid, mel, spk_mel, lf0_q, ene_q, mel.shape[1]

    def __getitem__(self, idx):
        """
        返回一对样本以及二元对标签：
          fid, mel, spk_mel, lf0_q, ene_q, length,
          fid2, mel2, spk_mel2, lf0_q2, ene_q2, length2,
          label (1=同说话人, 0=异说话人)
        """
        # --- 1. Anchor 样本（原有逻辑，变量名未改） ---
        fid = self.fids[idx]
        mel_path = self.mel_paths[idx].replace('/data/', '/mnt/sepc621-old/data/')
        lf0_path = self.lf0_paths[idx].replace('/data/', '/mnt/sepc621-old/data/')
        energy_path = self.energy_paths[idx].replace('/data/', '/mnt/sepc621-old/data/')
        mel = np.load(mel_path)
        mel_ext = mel.copy()
        lf0 = np.load(lf0_path).reshape(-1)
        lf0_q = self.lf0_quantize(lf0)
        ene = np.load(energy_path).reshape(-1)
        ene_q = self.ene_quantize(ene)
        # 保证 segment 长度
        while mel_ext.shape[1] < self.segment_size:
            mel_ext = np.concatenate([mel_ext, mel], axis=1)
        pos1 = random.randint(0, mel_ext.shape[1] - self.segment_size)
        spk_mel = mel_ext[:, pos1:pos1 + self.segment_size]
        spk_mel = self.chunk_shuffle(spk_mel, self.chunk_size)
        min_len = min(mel.shape[1], len(lf0_q), len(ene_q))
        mel = mel[:, :min_len]
        lf0_q = lf0_q[:min_len]
        ene_q = ene_q[:min_len]

        # --- 2. 决定“正例/负例”及第二条样本索引 ---
        spk_anchor = self.spk_ids[idx]
        if random.random() < 0.5 and len(self.spk2indices[spk_anchor]) > 1:
            # 正例（同一个说话人，但不同样本）
            candidates = [i for i in self.spk2indices[spk_anchor] if i != idx]
            idx2 = random.choice(candidates)
            label = 1
        else:
            # 负例（不同说话人）
            other_spks = [s for s in self.spk2indices if s != spk_anchor]
            spk2 = random.choice(other_spks)
            idx2 = random.choice(self.spk2indices[spk2])
            label = 0

        # --- 3. 第二条样本（与上述逻辑完全对称） ---
        fid2 = self.fids[idx2]
        mel_path2 = self.mel_paths[idx2].replace('/data/', '/mnt/sepc621-old/data/')
        lf0_path2 = self.lf0_paths[idx2].replace('/data/', '/mnt/sepc621-old/data/')
        energy_path2 = self.energy_paths[idx2].replace('/data/', '/mnt/sepc621-old/data/')
        mel2 = np.load(mel_path2)
        mel_ext2 = mel2.copy()
        lf0_2 = np.load(lf0_path2).reshape(-1)
        lf0_q2 = self.lf0_quantize(lf0_2)
        ene2 = np.load(energy_path2).reshape(-1)
        ene_q2 = self.ene_quantize(ene2)
        while mel_ext2.shape[1] < self.segment_size:
            mel_ext2 = np.concatenate([mel_ext2, mel2], axis=1)
        pos2 = random.randint(0, mel_ext2.shape[1] - self.segment_size)
        spk_mel2 = mel_ext2[:, pos2:pos2 + self.segment_size]
        spk_mel2 = self.chunk_shuffle(spk_mel2, self.chunk_size)
        min_len2 = min(mel2.shape[1], len(lf0_q2), len(ene_q2))
        mel2 = mel2[:, :min_len2]
        lf0_q2 = lf0_q2[:min_len2]
        ene_q2 = ene_q2[:min_len2]

        return (fid, mel, spk_mel, lf0_q, ene_q, mel.shape[1],
                fid2, mel2, spk_mel2, lf0_q2, ene_q2, mel2.shape[1],
                label)

    def process_meta(self, filename):
        with open(filename, "r", encoding="utf-8") as f:
            fids = []
            mel_paths = []
            lf0_paths = []
            energy_paths = []
            for line in f.readlines():
                fid, _, mel_path, lf0_path, energy_path, *_ = line.strip("\n").split("|")
                fids.append(fid)
                mel_paths.append(mel_path)
                lf0_paths.append(lf0_path)
                energy_paths.append(energy_path)
            return fids, mel_paths, lf0_paths, energy_paths
    #    fid = p333_001, mel_path = ./preprocessed/mels/p333_001.npy  lf0 = ./preprocessed/lf0s/p333_001.npy  energy = ./preprocessed/energy/p333_001.npy

# @staticmethod
    # TODO: 把 DataLoader 拿到的单条 pair（正/负对）组成 batch，并且统一特征维度
    # def collate_fn(batch):
    #     """
    #        batch: a list of data (fid, mel, mel_ext, mel.shape[1])
    #     """
    #     fids = np.array([data[0] for data in batch])
    #     mels = [data[1] for data in batch]
    #     spk_mel = np.array([data[2] for data in batch])
    #     lf0s = [data[3] for data in batch]
    #     enes = [data[4] for data in batch]
    #     lens = np.array([data[5] for data in batch])
    #     lens_batch = torch.from_numpy(lens).to(torch.int32)
    #     spk_mel_batch = torch.from_numpy(spk_mel).to(torch.float32)
    #     mel_batch = [torch.from_numpy(mel.T) for mel in mels]
    #     mel_batch = torch.nn.utils.rnn.pad_sequence(mel_batch, batch_first=True)
    #     mel_batch = mel_batch.permute((0, 2, 1))
    #     lf0_batch = [torch.from_numpy(lf0).unsqueeze(1) for lf0 in lf0s]
    #     lf0_batch = torch.nn.utils.rnn.pad_sequence(lf0_batch, batch_first=True)
    #     lf0_batch = lf0_batch.squeeze(2)
    #     ene_batch = [torch.from_numpy(ene).unsqueeze(1) for ene in enes]
    #     ene_batch = torch.nn.utils.rnn.pad_sequence(ene_batch, batch_first=True)
    #     ene_batch = ene_batch.squeeze(2)
    #     return fids, mel_batch, spk_mel_batch, lf0_batch, ene_batch, lens_batch
    @staticmethod
    def collate_fn(batch):
        """
        batch 中每个元素形如：
        (fid1, mel1, spk_mel1, lf0_q1, ene_q1, len1,
         fid2, mel2, spk_mel2, lf0_q2, ene_q2, len2,
         label)
        返回：
          fids1, fids2,
          mel_batch1, mel_batch2,
          spk_mel_batch1, spk_mel_batch2,
          lf0_batch1, lf0_batch2,
          ene_batch1, ene_batch2,
          len_batch1, len_batch2,
          labels
        """
        # 拆分
        fids1, mels1, spk1, lf0s1, enes1, lens1, \
        fids2, mels2, spk2, lf0s2, enes2, lens2, labels = zip(*batch)

        # fids
        fids1 = list(fids1)
        fids2 = list(fids2)

        # mel padding & stack
        mel_t1 = [torch.from_numpy(m.T) for m in mels1]
        mel_t2 = [torch.from_numpy(m.T) for m in mels2]
        mel_batch1 = torch.nn.utils.rnn.pad_sequence(mel_t1, batch_first=True).permute(0,2,1)
        mel_batch2 = torch.nn.utils.rnn.pad_sequence(mel_t2, batch_first=True).permute(0,2,1)

        # spk_mel 都是固定 segment_size，直接 stack
        spk_batch1 = torch.from_numpy(np.stack(spk1)).float()
        spk_batch2 = torch.from_numpy(np.stack(spk2)).float()

        # lf0 padding & stack
        lf0_t1 = [torch.from_numpy(x).unsqueeze(1) for x in lf0s1]
        lf0_t2 = [torch.from_numpy(x).unsqueeze(1) for x in lf0s2]
        lf0_batch1 = torch.nn.utils.rnn.pad_sequence(lf0_t1, batch_first=True).squeeze(2)
        lf0_batch2 = torch.nn.utils.rnn.pad_sequence(lf0_t2, batch_first=True).squeeze(2)

        # energy padding & stack
        ene_t1 = [torch.from_numpy(x).unsqueeze(1) for x in enes1]
        ene_t2 = [torch.from_numpy(x).unsqueeze(1) for x in enes2]
        ene_batch1 = torch.nn.utils.rnn.pad_sequence(ene_t1, batch_first=True).squeeze(2)
        ene_batch2 = torch.nn.utils.rnn.pad_sequence(ene_t2, batch_first=True).squeeze(2)

        # lengths and labels
        len_batch1 = torch.tensor(lens1, dtype=torch.int32)
        len_batch2 = torch.tensor(lens2, dtype=torch.int32)
        labels     = torch.tensor(labels, dtype=torch.float32)

        return (fids1, fids2,
                mel_batch1, mel_batch2,
                spk_batch1, spk_batch2,
                lf0_batch1, lf0_batch2,
                ene_batch1, ene_batch2,
                len_batch1, len_batch2,
                labels)