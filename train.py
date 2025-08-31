import os
import yaml
import torch
import argparse
import numpy as np

from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import torch.nn.functional as F
from models import ModelCollection
from datasets import MelDataset
from utils import get_vocoder, get_param_num, log, synth_one_sample

def contrastive_criterion(z1, z2, labels, margin=0.5):
    """
    对比损失：
      label=1 (正例) 时 loss = 1 - cos(z1, z2)
      label=0 (负例) 时 loss = max(0, cos(z1, z2) - margin)
    inputs:
      z1, z2: [B, D] 归一化或未归一化的说话人 embedding
      labels: [B] 0/1 张量
    返回:
      标量平均 loss
    """
    # 计算余弦相似度，shape [B]
    cos_sim = F.cosine_similarity(z1, z2)
    # 正例：希望 cos_sim 趋近于 1
    pos_loss = 1.0 - cos_sim
    # 负例：希望 cos_sim <= margin
    neg_loss = F.relu(cos_sim - margin)
    # 按 labels 混合
    loss = labels * pos_loss + (1.0 - labels) * neg_loss
    return loss.mean()

def evaluate_step(model, dataloader):
    """
    对比验证：每个 batch 是一对（正/负）样本，
    我们分别对两条样本算一次 loss，然后对两条样本的各项指标取平均，
    再对所有 pair 再取一次平均。
    """
    sum_nll = 0.
    sum_con_kl = 0.
    sum_spk_kl = 0.
    sum_pro_kl = 0.
    sum_pro_reg = 0.
    sum_pit_kl = 0.
    sum_ene_kl = 0.
    total_pairs = 0

    for (
        f1, f2,
        mel1, mel2,
        spk1, spk2,
        lf0_1, lf0_2,
        ene1, ene2,
        len1, len2,
        labels
    ) in dataloader:
        # batch_size 个 pair
        B = mel1.size(0)
        # move to device
        mel1, mel2 = mel1.to(model.device), mel2.to(model.device)
        spk1, spk2 = spk1.to(model.device), spk2.to(model.device)
        lf0_1, lf0_2 = lf0_1.to(model.device), lf0_2.to(model.device)
        ene1, ene2 = ene1.to(model.device), ene2.to(model.device)
        len1, len2 = len1.to(model.device), len2.to(model.device)

        # —— 样本 1 —— #
        out1 = model(mel1, spk1, mel1, len1)
        nll1, con_kl1, spk_kl1, pro_kl1, pro_reg1, pit_kl1, ene_kl1 = \
            model.loss_fn(out1, mel1, lf0_1, ene1, len1)

        # —— 样本 2 —— #
        out2 = model(mel2, spk2, mel2, len2)
        nll2, con_kl2, spk_kl2, pro_kl2, pro_reg2, pit_kl2, ene_kl2 = \
            model.loss_fn(out2, mel2, lf0_2, ene2, len2)

        # 对这一对里的两条样本先做 batch 内平均，再累到总和
        # 这里用 (nll1 + nll2) / 2 等价于先平均再乘 B
        sum_nll      += ((nll1.item()      + nll2.item()     ) / 2) * B
        sum_con_kl   += ((con_kl1.item()   + con_kl2.item()  ) / 2) * B
        sum_spk_kl   += ((spk_kl1.item()   + spk_kl2.item()  ) / 2) * B
        sum_pro_kl   += ((pro_kl1.item()   + pro_kl2.item()  ) / 2) * B
        sum_pro_reg  += ((pro_reg1.item()  + pro_reg2.item() ) / 2) * B
        sum_pit_kl   += ((pit_kl1.item()   + pit_kl2.item()  ) / 2) * B
        sum_ene_kl   += ((ene_kl1.item()   + ene_kl2.item()  ) / 2) * B

        total_pairs += B

    # 返回对所有 pair 平均后的指标
    return (
        sum_nll      / total_pairs,
        sum_con_kl   / total_pairs,
        sum_spk_kl   / total_pairs,
        sum_pro_kl   / total_pairs,
        sum_pro_reg  / total_pairs,
        sum_pit_kl   / total_pairs,
        sum_ene_kl   / total_pairs,
    )


def main(args, configs):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Start training ...")
    preprocess_config, model_config, train_config = configs
    sampling_rate = preprocess_config["preprocessing"]["audio"]["sampling_rate"]

    trn_set = MelDataset(preprocess_config, subset='train')
    val_set = MelDataset(preprocess_config, subset='val')
    tst_set = MelDataset(preprocess_config, subset='test')
    batch_size = train_config["optimizer"]["batch_size"]

    # DataLoader(shuffle=True) 只是打乱了把哪些 idx “被取出来给 __getitem__”的顺序——也就是说，它会随机决定先取哪个下标，但不改变“下标→样本”的对应关系

    trn_loader = DataLoader(
        trn_set, batch_size=batch_size, num_workers=8, shuffle=True,
        collate_fn=MelDataset.collate_fn, pin_memory=True)
    val_loader = DataLoader(
        val_set, batch_size=batch_size, num_workers=8, shuffle=True,
        collate_fn=MelDataset.collate_fn, pin_memory=True)
    # 测试样本只有两条
    val_single_sampler = DataLoader(val_set, batch_size=1, shuffle=True)
    tst_single_sampler = DataLoader(tst_set, batch_size=1, shuffle=True)
    # Prepare model
    model = ModelCollection[args.mdl](preprocess_config, model_config, device).to(device)
    num_param = get_param_num(model)
    print("Number of Parameters:", num_param)

    # set optimizers
    lambda_contrast = train_config["optimizer"].get("lambda_contrast", 1.0)
    contrast_margin = train_config["optimizer"].get("contrast_margin", 0.5)
    learning_rate = train_config["optimizer"]["learning_rate"]
    betas = train_config["optimizer"]["betas"]
    eps = train_config["optimizer"]["eps"]
    optim = torch.optim.AdamW(model.parameters(), learning_rate, betas=betas, eps=eps)

    # Load vocoder
    vocoder = get_vocoder(model_config, device)

    # Training hyper-parameters

    total_step = train_config["step"]["total_step"]  # 训练的总步数（例如 200000）
    log_step = train_config["step"]["log_step"]  # 每隔多少步打印一次训练损失（例如 500）
    save_step = train_config["step"]["save_step"]  # 每隔多少步保存一次模型 checkpoint（例如 50000）
    val_step = train_config["step"]["val_step"]  # 每隔多少步跑一次验证集（例如 5000）
    stop_step = train_config["step"]["mi_stop"]  # C “升序”到最大值所需的步数
    # —— 各个 KL / 正则项的权重系数 ——
    con_gamma = train_config["optimizer"]["con_gamma"]  # 内容 KL 损失的权重（default 100.）
    spk_gamma = train_config["optimizer"]["spk_gamma"]  # 说话人 KL 损失的权重（default 10.）
    pro_gamma = train_config["optimizer"]["pro_gamma"]  # prosody（pitch+energy）KL 损失的权重（default 10.）
    pro_reg_w = train_config["optimizer"]["pro_reg_w"]  # prosody reg 项（对比 uniform prior）权重（default 100.）
    # —— 互信息（MI）系数 ——
    # 可以用命令行覆盖，或者读取 train.yaml
    con_mi = args.con_mi if args.con_mi is not None else train_config["optimizer"]["con_mi"]
    spk_mi = args.spk_mi if args.spk_mi is not None else train_config["optimizer"]["spk_mi"]
    pro_mi = train_config["optimizer"]["pro_mi"]
    #
    #
    #
    # total_step = train_config["step"]["total_step"]
    # log_step = train_config["step"]["log_step"]
    # save_step = train_config["step"]["save_step"]
    # val_step = train_config["step"]["val_step"]
    # con_gamma = train_config["optimizer"]["con_gamma"]
    # spk_gamma = train_config["optimizer"]["spk_gamma"]
    # pro_gamma = train_config["optimizer"]["pro_gamma"]
    # pro_reg_w = train_config["optimizer"]["pro_reg_w"]
    # con_mi = args.con_mi if args.con_mi is not None else train_config["optimizer"]["con_mi"]
    # spk_mi = args.spk_mi if ssargs.spk_mi is not None else train_config["optimizer"]["spk_mi"]
    # pro_mi = train_config["optimizer"]["pro_mi"]
    # stop_step = train_config["step"]["mi_stop"]

    # Experiment name
    exp_name = 'output-{}-c_{}_{}-s_{}_{}-p_{}_{}'.format(
        args.mdl, con_gamma, con_mi, spk_gamma, spk_mi, pro_gamma, pro_mi)

    # Load model checkpoint
    if args.restore_step:
        ckpt_path = os.path.join(
            exp_name, train_config["path"]["ckpt_path"], "{}.pth.tar".format(args.restore_step))
        ckpt = torch.load(ckpt_path)
        model.load_state_dict(ckpt["model"])

    # Init logger
    for p in train_config["path"].values():
        os.makedirs(os.path.join(exp_name, p), exist_ok=True)
    train_log_path = os.path.join(exp_name, train_config["path"]["log_path"], "train")
    val_log_path = os.path.join(exp_name, train_config["path"]["log_path"], "val")
    os.makedirs(train_log_path, exist_ok=True)
    os.makedirs(val_log_path, exist_ok=True)
    train_logger = SummaryWriter(train_log_path)
    val_logger = SummaryWriter(val_log_path)
    val_losses = []
    global_step = args.restore_step + 1
    while True:
        # TODO： 修改循环读取格式
        for (f1, f2,mel1, mel2,spk1, spk2,lf0_1, lf0_2,ene1, ene2,len1, len2,labels) in trn_loader:
            # move tensors to device
            mel1, mel2 = mel1.to(device), mel2.to(device)
            spk1, spk2 = spk1.to(device), spk2.to(device)
            lf0_1, lf0_2 = lf0_1.to(device), lf0_2.to(device)
            ene1, ene2 = ene1.to(device), ene2.to(device)
            len1, len2 = len1.to(device), len2.to(device)
            labels = labels.to(device)

            # zero gradients
            model.zero_grad(set_to_none=True)

            # forward for both samples
            out1 = model(mel1, spk1, mel1, len1)
            out2 = model(mel2, spk2, mel2, len2)

            # compute losses per sample
            nll1, con_kl1, spk_kl1, pro_kl1, pro_reg1, pit_kl1, ene_kl1 = \
                model.loss_fn(out1, mel1, lf0_1, ene1, len1)
            nll2, con_kl2, spk_kl2, pro_kl2, pro_reg2, pit_kl2, ene_kl2 = \
                model.loss_fn(out2, mel2, lf0_2, ene2, len2)

            # contrastive loss on speaker embeddings
            z1 = out1['z_spk'].mean(dim=2)
            z2 = out2['z_spk'].mean(dim=2)
            contrast_loss = contrastive_criterion(z1, z2, labels)

            # schedule MI coefficients
            con_c = np.clip(con_mi / stop_step * global_step, 0, con_mi)
            spk_c = np.clip(spk_mi / stop_step * global_step, 0, spk_mi)
            pro_c = np.clip(pro_mi / stop_step * global_step, 0, pro_mi)

            # aggregate total loss
            loss = (
                    (nll1 + nll2)
                    + con_gamma * ((con_kl1 - con_c).abs() + (con_kl2 - con_c).abs())
                    + spk_gamma * ((spk_kl1 - spk_c).abs() + (spk_kl2 - spk_c).abs())
                    + pro_gamma * (pro_kl1.abs() + pro_kl2.abs())
                    + pro_reg_w * ((pro_reg1 - pro_c).abs() + (pro_reg2 - pro_c).abs())
                    + lambda_contrast * contrast_loss
            )
            loss.backward()
            optim.step()
        # for fids, mels, spk_mels, lf0_q, ene_q, lens in trn_loader:
        #     mels = mels.to(device)
        #     spk_mels = spk_mels.to(device)
        #     lf0_q = lf0_q.to(device)
        #     ene_q = ene_q.to(device)
        #     lens = lens.to(device)
        #     model.zero_grad(set_to_none=True)
        #     outputs = model(mels, spk_mels, mels, lens)
        #     nll, con_kl, spk_kl, pro_kl, pro_reg, pit_kl, ene_kl = model.loss_fn(outputs, mels, lf0_q, ene_q, lens)
        #     con_c = np.clip(con_mi / stop_step * global_step, 0, con_mi)
        #     spk_c = np.clip(spk_mi / stop_step * global_step, 0, spk_mi)
        #     pro_c = np.clip(pro_mi / stop_step * global_step, 0, pro_mi)
        #     loss = (nll + con_gamma * (con_kl - con_c).abs()
        #             + spk_gamma * (spk_kl - spk_c).abs()
        #             + pro_gamma * pro_kl.abs() + pro_reg_w * (pro_reg - pro_c).abs())
        #     loss.backward()
        #     optim.step()
            # log_step = 500
            # ===== 日志 (Training) =====
            if global_step % log_step == 0:
                # 将两条样本的指标取平均
                avg_nll = (nll1.item() + nll2.item()) / 2
                avg_con_kl = (con_kl1.item() + con_kl2.item()) / 2
                avg_spk_kl = (spk_kl1.item() + spk_kl2.item()) / 2
                avg_pro_kl = (pro_kl1.item() + pro_kl2.item()) / 2
                avg_pro_reg = (pro_reg1.item() + pro_reg2.item()) / 2
                avg_pit_kl = (pit_kl1.item() + pit_kl2.item()) / 2
                avg_ene_kl = (ene_kl1.item() + ene_kl2.item()) / 2
                cont_loss = contrast_loss.item()

                losses = [
                    avg_nll, avg_con_kl, avg_spk_kl,
                    avg_pro_kl, avg_pro_reg, avg_pit_kl,
                    avg_ene_kl, cont_loss
                ]
                message1 = f"Step {global_step}/{total_step}, "
                message2 = (
                    f"NLL: {avg_nll:.3f}, con-kl: {avg_con_kl:.3f}, spk-kl: {avg_spk_kl:.3f}, "
                    f"pro-kl: {avg_pro_kl:.3f}, pro-reg: {avg_pro_reg:.3f}, pit-kl: {avg_pit_kl:.3f}, "
                    f"ene-kl: {avg_ene_kl:.3f}, contrast: {cont_loss:.3f}"
                )
                with open(os.path.join(train_log_path, "log.txt"), "a") as f:
                    f.write(message1 + message2 + "\n")
                print(message1 + message2)
                # 把 contrastive loss 也传给 tensorboard
                log(train_logger, global_step, losses=losses, model=args.mdl)

            # ===== 验证 (Validation) =====
            if global_step % val_step == 0:
                model.eval()
                val_nll, val_con_kl, val_spk_kl, val_pro_kl, val_pro_reg, val_pit_kl, val_ene_kl = \
                    evaluate_step(model, val_loader)
                # 如果你也想对验证集算 contrastive loss，可在这里调用 contrastive_criterion
                log(
                    val_logger,
                    step=global_step,
                    model=args.mdl,
                    losses=[
                        val_nll, val_con_kl, val_spk_kl,
                        val_pro_kl, val_pro_reg, val_pit_kl,
                        val_ene_kl
                    ]
                )
                message = (
                    f"Val-NLL: {val_nll:.3f}, val-con-kl: {val_con_kl:.3f}, val-spk-kl: {val_spk_kl:.3f}, "
                    f"val-pro-kl: {val_pro_kl:.3f}, val-pro-reg: {val_pro_reg:.3f}, "
                    f"val-pit-kl: {val_pit_kl:.3f}, val-ene-kl: {val_ene_kl:.3f}"
                )
                with open(os.path.join(val_log_path, "log.txt"), "a") as f:
                    f.write(message + "\n")
                print(message)
                val_losses.append([
                    val_nll, val_con_kl, val_spk_kl,
                    val_pro_kl, val_pro_reg, val_pit_kl, val_ene_kl
                ])



            # if global_step % log_step == 0:
            #     losses = [nll.item(), con_kl.item(), spk_kl.item(), pro_kl.item(),
            #               pro_reg.item(), pit_kl.item(), ene_kl.item()]
            #     message1 = "Step {}/{}, ".format(global_step, total_step)
            #     message2 = "NLL: {:.3f}, con-kl: {:.3f}, spk-kl: {:.3f}," \
            #                " pro-kl: {:.3f}, pro-reg: {:.3f}, pit-kl: {:.3f}, ene-kl: {:.3f}".format(*losses)
            #     with open(os.path.join(train_log_path, "log.txt"), "a") as f:
            #         f.write(message1 + message2 + "\n")
            #     print(message1 + message2)
            #     log(train_logger, global_step, losses=losses, model=args.mdl)
            # # val_step = 5000
            # if global_step % val_step == 0:
            #     model.eval()
            #     val_nll, val_con_kl, val_spk_kl, val_pro_kl, val_pro_reg, val_pit_kl, val_ene_kl = evaluate_step(model, val_loader)
            #     log(val_logger, step=global_step, model=args.mdl,
            #         losses=[val_nll, val_con_kl, val_spk_kl, val_pro_kl,
            #                 val_pro_reg, val_pit_kl, val_ene_kl])
            #     message = "Val-NLL: {:.3f}, val-con-kl: {:.3f}, val-spk-kl: {:.3f}," \
            #               " val-pro-kl: {:.3f}, val-pro-reg: {:.3f} val-pit-kl: {:.3f}, val-ene-kl: {:.3f}".format(
            #         val_nll, val_con_kl, val_spk_kl, val_pro_kl, val_pro_reg, val_pit_kl, val_ene_kl)
            #     with open(os.path.join(val_log_path, "log.txt"), "a") as f:
            #         f.write(message + "\n")
            #     print(message)
            #     val_losses.append(
            #         [val_nll, val_con_kl, val_spk_kl, val_pro_kl, val_pro_reg, val_pit_kl, val_ene_kl])
                # reconstruction
                # 随机抽取一条语音，可能重复，每次都重新随机打乱
                # _, val_mels, val_spk_mels, _, _, val_lens = next(iter(val_single_sampler))
                # _, tst_mels, tst_spk_mels, _, _, tst_lens = next(iter(tst_single_sampler))
                # val_mels = val_mels.to(device)
                # tst_mels = tst_mels.to(device)
                # val_spk_mels = val_spk_mels.to(device)
                # tst_spk_mels = tst_spk_mels.to(device)
                # tst_pro_mels = tst_mels[:, :, :val_lens.detach().cpu().numpy()[0]]
                # val_lens = val_lens.to(device)
                # tst_lens = tst_lens.to(device)
                # with torch.no_grad():
                #     pro_cvt = model.pitch_shift(
                #         val_mels, val_spk_mels, val_lens, shift=1)['x_hat']
                #     spk_cvt = model(
                #         val_mels, tst_spk_mels, val_mels, val_lens)['x_hat']
                # src_fig, src_wav = synth_one_sample(
                #     val_mels, val_lens, vocoder, model_config, preprocess_config)
                # log(val_logger, step=global_step, fig=src_fig,
                #     tag="Val/step-{}-0-src_mel".format(global_step))
                # log(val_logger, step=global_step, audio=src_wav, sampling_rate=sampling_rate,
                #     tag="Val/step-{}-0-src_wav".format(global_step))
                # pro_cvt_fig, pro_cvt_wav = synth_one_sample(
                #     pro_cvt, val_lens, vocoder, model_config, preprocess_config)
                # log(val_logger, step=global_step, fig=pro_cvt_fig,
                #     tag="Val/step-{}-1-pit-cvt_mel".format(global_step))
                # log(val_logger, step=global_step, audio=pro_cvt_wav, sampling_rate=sampling_rate,
                #     tag="Val/step-{}-1-pit-cvt_wav".format(global_step))
                # spk_cvt_fig, spk_cvt_wav = synth_one_sample(
                #     spk_cvt, val_lens, vocoder, model_config, preprocess_config)
                # log(val_logger, step=global_step, fig=spk_cvt_fig,
                #     tag="Val/step-{}-1-spk-cvt_mel".format(global_step))
                # log(val_logger, step=global_step, audio=spk_cvt_wav, sampling_rate=sampling_rate,
                #     tag="Val/step-{}-1-spk-cvt_wav".format(global_step))
                # tgt_fig, tgt_wav = synth_one_sample(
                #     tst_pro_mels, tst_lens, vocoder, model_config, preprocess_config)
                # log(val_logger, step=global_step, fig=tgt_fig,
                #     tag="Val/step-{}-2-tgt_mel".format(global_step))
                # log(val_logger, step=global_step, audio=tgt_wav, sampling_rate=sampling_rate,
                #     tag="Val/step-{}-2-tgt_wav".format(global_step))
                # model.train()

            # save_step =50000
            if global_step % save_step == 0:
                torch.save(
                    {"model": model.state_dict(), "optimizer": optim.state_dict()},
                    os.path.join(
                        exp_name, train_config["path"]["ckpt_path"], "{}.pth.tar".format(global_step)))
            global_step += 1
            # total_step = 200000
            if global_step > total_step:
                avg_val_losses = np.array(val_losses).mean(axis=0).tolist()
                print("Overall: Val-NLL: {:.3f}, val-con-kl: {:.3f},"
                      " val-spk-kl: {:.3f}, val-pro-kl: {:.3f},"
                      " val-pro-reg: {:.3f} val-pit-kl: {:.3f}, val-ene-kl: {:.3f}".format(*avg_val_losses))
                quit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--restore_step", type=int, default=0)
    parser.add_argument("--mdl", type=str, choices=['CCDPJ', 'DCDPJ'], help='model type')
    parser.add_argument(
        "-p", "--preprocess_config", type=str, required=True, help="path to preprocess.yaml")
    parser.add_argument(
        "-m", "--model_config", type=str, required=True, help="path to model.yaml")
    parser.add_argument(
        "-t", "--train_config", type=str, required=True, help="path to train.yaml")
    parser.add_argument("--con_mi", type=float, default=None)
    parser.add_argument("--spk_mi", type=float, default=None)
    args = parser.parse_args()

    # Read Config
    preprocess_config = yaml.load(open(args.preprocess_config, "r"), Loader=yaml.FullLoader)
    model_config = yaml.load(open(args.model_config, "r"), Loader=yaml.FullLoader)
    train_config = yaml.load(open(args.train_config, "r"), Loader=yaml.FullLoader)
    configs = (preprocess_config, model_config, train_config)
    main(args, configs)
