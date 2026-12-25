from __future__ import absolute_import, division, print_function

import os
import json
import argparse
from collections import namedtuple
import torch
import torch.optim as optim
from easydict import EasyDict as edict

from actor_critic import ActorCritic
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
    print(uids)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=str, default="config/UPGPR/mooc.json", help="Config file."
    )

    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = edict(json.load(f))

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
