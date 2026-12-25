from __future__ import absolute_import, division, print_function

import os
import json
import argparse
from collections import namedtuple
import torch
import torch.optim as optim
from easydict import EasyDict as edict

from actor_critic import ActorCritic

# kg_env 文件中可以打印路径
from kg_env import BatchKGEnvironment
from utils import *
from validate import *

logger = None


class ACDataLoader(object):
    def __init__(self, uids, batch_size):
        self.uids = np.array(uids)
        self.num_users = len(uids)
        self.batch_size = batch_size
        self.reset()

    def reset(self):
        self._rand_perm = np.random.permutation(self.num_users)
        self._start_idx = 0
        self._has_next = True

    def has_next(self):
        return self._has_next

    def get_batch(self):
        if not self._has_next:
            return None
        # Multiple users per batch
        end_idx = min(self._start_idx + self.batch_size, self.num_users)
        batch_idx = self._rand_perm[self._start_idx: end_idx]
        batch_uids = self.uids[batch_idx]
        self._has_next = self._has_next and end_idx < self.num_users
        self._start_idx = end_idx
        return batch_uids.tolist()


def train(args, kg_args):
    env = BatchKGEnvironment(
        # "tmp_dir": "tmp/xmooc"
        args.tmp_dir,
        kg_args,
        args.max_acts,
        max_path_len=args.max_path_len,
        state_history=args.state_history,
        reward_function=args.reward,
        use_pattern=args.use_pattern,
    )
    # 从知识图谱中获取所有的用户（"user"）实体。env.kg("user").keys() 返回所有用户的 ID 列表（uids）
    uids = list(env.kg("user").keys())
    # 这个数据加载器用于批量加载训练数据，输入为用户 ID 列表和批量大小
    dataloader = ACDataLoader(uids, args.batch_size)

    # 初始化 Actor-Critic 模型
    model = ActorCritic(
        env.state_dim,  # 环境状态的维度
        env.act_dim,  # 动作空间的维度
        gamma=args.gamma,  # 折扣因子，决定了未来奖励的影响程度
        hidden_sizes=args.hidden,  # 隐藏层的大小
        modified_policy=args.modified_policy,  # 是否修改了策略
        embed_size=env.embed_size,  # 嵌入的大小（例如，实体和关系的嵌入维度）
    ).to(args.device)
    logger.info("Parameters:" + str([i[0] for i in model.named_parameters()]))
    # 使用 Adam 优化器来优化模型参数，学习率为 args.lr
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    avg_reward = 0
    # epochs_no_improve = 0
    # max_hit_rate_validation_set = 0
    # patience = args.patience

    # 这些列表用于存储每个批次的损失、策略损失、价值损失、熵损失和奖励，用于后续的报告和计算平均值
    total_losses, total_plosses, total_vlosses, total_entropy, total_rewards = (
        [],
        [],
        [],
        [],
        [],
    )
    step = 0
    model.train()
    for epoch in range(1, args.epochs + 1):
        ### Start epoch ###
        dataloader.reset()
        while dataloader.has_next():
            # 从数据加载器中获取一个批次的用户 ID
            batch_uids = dataloader.get_batch()
            ### Start batch episodes ###
            # 重置环境并返回初始状态，batch_uids 是当前批次的用户 ID
            batch_state = env.reset(batch_uids)  # numpy array of [bs, state_dim]
            # 初始化训练过程的状态，表示训练还没有结束
            done = False
            while not done:
                # 获取当前批次的动作掩码，可能用于屏蔽掉某些不可用的动作
                batch_act_mask = env.batch_action_mask(
                    dropout=args.act_dropout
                )  # numpy array of size [bs, act_dim]
                # 获取当前批次的动作嵌入（可能是动作的向量表示）
                batch_act_embeddings = (
                    env.batch_action_embeddings()
                )  # numpy array of size [bs, 2*embed_size, act_dim]
                # 根据当前状态、动作掩码和动作嵌入，使用 Actor-Critic 模型选择一个动作
                batch_act_idx = model.select_action(
                    batch_state, batch_act_mask, batch_act_embeddings, args.device
                )  # int
                # 执行选定的动作，并返回新的状态、奖励和结束标志（done），表示是否已完成一个回合
                batch_state, batch_reward, done = env.batch_step(batch_act_idx)
                # 将当前的奖励存入模型
                model.rewards.append(batch_reward)
            ### End of episodes ###

            # 随着训练的进行，学习率逐渐衰减，直到达到最小值 1e-4
            lr = args.lr * max(
                1e-4, 1.0 - float(step) / (args.epochs * len(uids) / args.batch_size)
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            # Update policy
            total_rewards.append(np.sum(model.rewards))
            # 更新模型参数，返回当前的总损失（loss）、策略损失（ploss）、价值损失（vloss）和熵损失（eloss）
            loss, ploss, vloss, eloss = model.update(
                optimizer, args.device, args.ent_weight
            )
            total_losses.append(loss)
            total_plosses.append(ploss)
            total_vlosses.append(vloss)
            total_entropy.append(eloss)
            step += 1

            # Report performance
            if step > 0 and step % 100 == 0:
                avg_reward = np.mean(total_rewards) / args.batch_size
                avg_loss = np.mean(total_losses)
                avg_ploss = np.mean(total_plosses)
                avg_vloss = np.mean(total_vlosses)
                avg_entropy = np.mean(total_entropy)
                (
                    total_losses,
                    total_plosses,
                    total_vlosses,
                    total_entropy,
                    total_rewards,
                ) = ([], [], [], [], [])
                logger.info(
                    "epoch/step={:d}/{:d}".format(epoch, step)
                    + " | loss={:.5f}".format(avg_loss)
                    + " | ploss={:.5f}".format(avg_ploss)
                    + " | vloss={:.5f}".format(avg_vloss)
                    + " | entropy={:.5f}".format(avg_entropy)
                    + " | reward={:.5f}".format(avg_reward)
                )
        ### END of epoch ###

        # 保存当前模型的参数到文件，每个 epoch 会保存一个临时模型文件
        tmp_policy_file = "{}/tmp_policy_model_epoch_{}.ckpt".format(
            args.log_dir, epoch
        )
        policy_file = "{}/policy_model_epoch_{}.ckpt".format(args.log_dir, epoch)
        torch.save(model.state_dict(), tmp_policy_file)

    # # 打印路径
    # print("==================================\n", env.print_path())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=str, default="config/UPGPR/xmooc.json", help="Config file."
    )

    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = edict(json.load(f))

    # "data_dir": "data/xmooc/processed_files"
    # "tmp_dir": "tmp/xmooc"
    args = config.TRAIN_AGENT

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
    train(args, config.KG_ARGS)
    if args.use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
