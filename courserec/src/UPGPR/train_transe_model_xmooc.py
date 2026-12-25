from __future__ import absolute_import, division, print_function

import os
import argparse
import torch
import torch.optim as optim
import numpy as np

from utils import *
from data_utils import DataLoader
from transe_model import KnowledgeEmbedding
from easydict import EasyDict as edict
import json

logger = None


def train(config):
    args = config.TRAIN_EMBEDS
    kg_args = config.KG_ARGS

    dataset = load_dataset(args.tmp_dir)
    # 加载训练知识图谱嵌入所需的数据。
    dataloader = DataLoader(
        dataset, args.batch_size, args.use_user_relations, args.use_entity_relations
    )
    # 计算训练期间的总交互次数。dataset.interactions.size 表示数据集中所有交互（例如用户和课程之间的关系）数量
    interactions_to_train = args.epochs * dataset.interactions.size

    model = KnowledgeEmbedding(dataset, args, kg_args).to(args.device)
    logger.info("Parameters:" + str([i[0] for i in model.named_parameters()]))
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # 用于记录训练的总步骤数
    steps = 0
    # 记录当前平滑的损失，用于减少梯度震荡
    smooth_loss = 0.0
    # 初始化为无穷大，用于保存最佳的验证损失，进行早停判断
    min_val_loss = np.Inf
    # 最大容忍没有改进的轮数，用于早停策略
    patience = args.patience
    # 记录在当前训练过程中没有改进的轮数
    epochs_no_improve = 0

    for epoch in range(1, args.epochs + 1):
        # 重置数据加载器，确保每一轮都从头开始读取数据。
        dataloader.reset()
        # 初始化当前轮次的损失为 0
        loss = 0
        # 当数据加载器还有数据时，开始训练下一个批次
        while dataloader.has_next():
            # Set learning rate.
            # 动态调整学习率。随着训练的进行，学习率会逐渐减小，直到达到最小值 1e-4
            lr = args.lr * max(
                1e-4,
                1.0
                - dataloader.finished_interaction_number / float(interactions_to_train),
            )
            # 遍历优化器的参数组，设置每个参数组的学习率
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            # Get training batch.
            # 获取当前批次的样本索引，将批次的索引转换为 PyTorch 张量，并移到指定设备（GPU 或 CPU）
            batch_idxs = dataloader.get_batch()
            batch_idxs = torch.from_numpy(batch_idxs).to(args.device)

            # Train model
            # 清除之前的梯度
            optimizer.zero_grad()
            # 通过模型计算当前批次的训练损失
            train_loss = model(batch_idxs)
            # 反向传播，计算梯度
            train_loss.backward()
            # 对梯度进行裁剪，避免梯度爆炸
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            # 更新模型参数
            optimizer.step()

            # 更新平滑损失，用于记录每个训练步骤的损失
            smooth_loss += train_loss.item() / args.steps_per_checkpoint
            # 累积当前轮的总损失
            loss += train_loss.item()

            steps += 1
            # 每训练 steps_per_checkpoint 步，输出一次训练进度，包括当前轮次、已训练的交互次数、学习率和当前平滑损失
            if steps % args.steps_per_checkpoint == 0:
                logger.info(
                    "Epoch: {:02d} | ".format(epoch)
                    + "Interactions: {:d}/{:d} | ".format(
                        dataloader.finished_interaction_number, interactions_to_train
                    )
                    + "Lr: {:.5f} | ".format(lr)
                    + "Smooth loss: {:.5f}".format(smooth_loss)
                )
                smooth_loss = 0.0

        file_name = "{}/transe_model_sd_epoch_{}.ckpt".format(args.log_dir, epoch)
        # 将模型的状态字典（参数）保存到文件中
        torch.save(model.state_dict(), file_name)
        if args.use_wandb:
            wandb.log({"Loss": loss})

        # 早停法：如果在 patience 轮内没有改善（即损失没有降低），则提前停止训练
        if epoch > args.min_epochs:
            if loss < min_val_loss:
                epochs_no_improve = 0
                min_val_loss = loss
                torch.save(model.state_dict(), file_name)
            else:
                epochs_no_improve += 1

            if epochs_no_improve == patience:
                print("Early stopping after {} epochs".format(epoch))
                # set epochs to number of epochs of best model
                args.epochs = int(epoch - patience)
                break

            if epoch == args.epochs:
                print(
                    "Stoppping after {} epochs, best policy after {}".format(
                        epoch, int((epoch - epochs_no_improve))
                    )
                )
                args.epochs = int(epoch - epochs_no_improve)


def extract_embeddings(args, kg_args):
    # 提取训练后的嵌入向量（embeddings） 的功能，包括 实体嵌入 和 关系嵌入
    """Note that last entity embedding is of size [vocab_size+1, d]."""
    # 构造保存模型权重的文件路径，使用训练的最终轮数 args.epochs 来指定模型文件
    model_file = "{}/transe_model_sd_epoch_{}.ckpt".format(args.log_dir, args.epochs)
    print("Load embeddings", model_file)
    state_dict = torch.load(model_file, map_location=lambda storage, loc: storage)

    embeds = {}
    # 这是一个字典，用来存储每个实体的嵌入向量
    embeds_entity = {
        e: state_dict[f"{e}.weight"].cpu().data.numpy()[:-1]
        # 包含所有实体的列表
        for e in kg_args.entities
    }  # Must remove last dummy 'user' with 0 embed.

    # 这是一个字典，用来存储每个关系的嵌入向量
    embeds_relation = {
        r: (
            # 从模型权重中提取每个关系的嵌入矩阵，并将其转换为 NumPy 数组
            state_dict[f"{r}"].cpu().data.numpy()[0],
            # 提取每个关系的偏置项（bias），通常与嵌入矩阵一起使用
            state_dict[f"{r}_bias.weight"].cpu().data.numpy(),
        )
        # 包含所有关系的名称
        for r in kg_args.item_relation.keys()
    }

    # 如果启用了用户关系（通过 args.use_user_relations 配置），则从模型权重中提取与用户相关的关系嵌入
    if args.use_user_relations == True:
        embeds_relation.update(
            {
                r: (
                    state_dict[f"{r}"].cpu().data.numpy()[0],
                    state_dict[f"{r}_bias.weight"].cpu().data.numpy(),
                )
                for r in kg_args.user_relation.keys()
            }
        )

    # 如果启用了实体关系（通过 args.use_entity_relations 配置），则从模型权重中提取与实体相关的关系嵌入
    if args.use_entity_relations == True:
        embeds_relation.update(
            {
                r: (
                    state_dict[f"{r}"].cpu().data.numpy()[0],
                    state_dict[f"{r}_bias.weight"].cpu().data.numpy(),
                )
                for r in kg_args.entity_relation.keys()
            }
        )

    # 从配置中提取交互关系（通常指用户和物品之间的关系，例如用户与课程的交互）
    embeds_relation.update(
        {
            kg_args.interaction: (
                state_dict[f"{kg_args.interaction}"].cpu().data.numpy()[0],
                state_dict[f"{kg_args.interaction}_bias.weight"].cpu().data.numpy(),
            )
        }
    )

    embeds.update(embeds_entity)  # 存储的是所有实体的嵌入
    embeds.update(embeds_relation)  # 存储的是所有关系的嵌入

    # 将提取的嵌入保存到指定的临时目录中（args.tmp_dir）
    save_embed(args.tmp_dir, embeds, args.use_wandb)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=str, default="config/UPGPR/xmooc.json", help="Config file."
    )

    args = parser.parse_args()

    with open(args.config, "r") as f:
        # 将配置文件创建一个字典
        config = edict(json.load(f))

    # 获取训练配置
    # "data_dir": "data/xmooc/processed_files",
    # "tmp_dir": "tmp/xmooc",
    # "name": "train_transe_model_xmooc",
    args = config.TRAIN_EMBEDS

    assert (
            args.min_epochs < args.epochs
    ), "Minimum number of epochs should be lower than total number of epochs."

    if args.use_wandb:
        wandb.init(
            project=args.wandb_project_name, name=args.wandb_run_name, config=args
        )

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    args.device = torch.device("cuda") if torch.cuda.is_available() else "cpu"

    args.log_dir = "{}/{}".format(args.tmp_dir, args.name)
    if not os.path.isdir(args.log_dir):
        os.makedirs(args.log_dir)

    global logger
    logger = get_logger(args.log_dir + "/train_log.txt")
    logger.info(args)

    set_random_seed(args.seed)
    # 模型训练
    train(config)
    # 调用 extract_embeddings 函数，提取训练过程中学到的嵌入。config.KG_ARGS 包含与 KG 相关的参数
    extract_embeddings(args, config.KG_ARGS)

    if args.use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
