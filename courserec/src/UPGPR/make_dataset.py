from __future__ import absolute_import, division, print_function

import os
import argparse
import random
import wandb
import pickle
import random
from sklearn.model_selection import train_test_split
import json

from utils import *
from data_utils import Dataset
from knowledge_graph import KnowledgeGraph
from easydict import EasyDict as edict


def generate_labels(data_dir, filename):
    enrolment_file = f"{data_dir}/{filename}"
    user_courses = {}  # {uid: [cid,...], ...}
    with open(enrolment_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            arr = line.split(" ")
            user_idx = int(arr[0])
            course_idx = int(arr[1])
            if user_idx not in user_courses:
                user_courses[user_idx] = []
            user_courses[user_idx].append(course_idx)
    # 返回的是{uid: [cid,...], ...}  用户和课程列表的交互字典
    return user_courses


def split_train_test_data_by_user(
        data_dir, ratio=0.8, ratio_validation=0.5, data_file="enrolments.txt"
):
    # path = data_dir + "/" + data_file
    # with open(path, "rb") as f:
    #     learner_courses = pickle.load(f)
    learner_courses = generate_labels(data_dir, data_file)
    train_data = []
    test_data = []
    validation_data = []
    for learner in learner_courses:
        courses = learner_courses[learner]
        l_train_data, l_validation_test_data = train_test_split(
            courses, train_size=ratio
        )
        l_validation_data, l_test_data = train_test_split(
            l_validation_test_data, train_size=ratio_validation
        )

        for c in l_train_data:
            train_data.append(f"{learner} {c}\n")
        for c in l_validation_data:
            validation_data.append(f"{learner} {c}\n")
        for c in l_test_data:
            test_data.append(f"{learner} {c}\n")

    random.shuffle(train_data)
    random.shuffle(test_data)
    random.shuffle(validation_data)

    create_data_file(data_dir, train_data, "train.txt")
    create_data_file(data_dir, validation_data, "valid1.txt")
    create_data_file(data_dir, test_data, "test.txt")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=str, default="config/UPGPR/mooc.json", help="Config file."
    )
    args = parser.parse_args()

    with open(args.config, "r") as f:
        # 将 JSON 数据转换为 edict 类型（edict 是一种支持点（.）访问的字典，类似于 Namespace`），使得访问配置更方便
        config = edict(json.load(f))

    # "PREPROCESS": {
    #     "data_dir": "data/mooc/processed_files",
    #     "tmp_dir": "tmp/mooc",
    #     "seed": 23,
    #     "ratio": 0.8,   # 指定训练数据与总数据的划分比例。例如，0.8 表示 80% 的数据用于训练，其余 20% 用于测试。
    #     "ratio_validation": 0.5,   # 验证集 占 测试 数据的比例。
    #     "data_file": "enrolments.txt",
    #     "use_user_relations": false,   # 使用用户之间的关系
    #     "use_entity_relations": false,
    #     "use_wandb": false,
    #     "wandb_project_name": "project_name",
    #     "wandb_run_name": "run_name"
    # },
    args = config.PREPROCESS

    # 设置随机种子，确保实验结果的可复现性
    set_random_seed(args.seed)

    # 如果配置中 use_wandb 为 True，则会初始化 wandb：
    # wandb.init(...)：初始化 wandb 实验，传入项目名称、运行名称以及配置文件内容。wandb 用于记录和可视化训练过程
    if args.use_wandb:
        wandb.init(
            project=args.wandb_project_name,
            name=args.wandb_run_name,
            config=config.PREPROCESS,
        )

    # Create train and test data
    # split_train_test_data(args.dataset, ratio=args.ratio, ratio_validation=args.ratio_validation, data_file=args.data_file)

    print(args)
    # 根据用户信息将数据集划分为训练集、验证集和测试集
    #   args.ratio：训练集与测试集的比例。
    #   args.ratio_validation：验证集占测试集比例。
    #   args.data_file：存储数据的文件。
    split_train_test_data_by_user(
        args.data_dir,
        ratio=args.ratio,
        ratio_validation=args.ratio_validation,
        data_file=args.data_file,
    )

    # Create MoocDataset instance for dataset.
    # ========== BEGIN ========== #
    print(f"Loading dataset from folder: {args.data_dir}")
    if not os.path.isdir(args.tmp_dir):
        os.makedirs(args.tmp_dir)
    # 加载数据集。数据集存储在 args.data_dir 指定的目录，并使用 config.KG_ARGS 中的配置参数（知识图谱相关配置）
    dataset = Dataset(args.data_dir, config.KG_ARGS)
    # 将加载的数据集保存到临时目录 args.tmp_dir 中，如果使用 wandb，则会记录该过程
    save_dataset(args.tmp_dir, dataset, args.use_wandb)

    # Generate knowledge graph instance.
    # ========== BEGIN ========== #
    print("Creating knowledge graph from dataset...")
    # dataset = load_dataset(args.tmp_dir)
    kg = KnowledgeGraph(
        dataset,  # 使用 dataset 创建一个知识图谱对象 kg
        config.KG_ARGS,  # config.KG_ARGS 包含与知识图谱相关的配置
        use_user_relations=args.use_user_relations,
        use_entity_relations=args.use_entity_relations,
    )
    kg.compute_degrees()  # 计算知识图谱中各实体的度数（即每个实体与其他实体的连接数量）
    save_kg(args.tmp_dir, kg, args.use_wandb)  # 将创建的知识图谱保存到临时目录
    # =========== END =========== #

    # Genereate train/test labels.
    # ========== BEGIN ========== #
    print("Generate train/test labels.")
    # 从数据文件中生成训练、测试和验证标签。
    train_labels = generate_labels(args.data_dir, "train.txt")
    test_labels = generate_labels(args.data_dir, "test.txt")
    validation_labels = generate_labels(args.data_dir, "valid1.txt")

    # 将生成的训练、测试和验证标签保存到临时目录中
    save_labels(args.tmp_dir, train_labels, mode="train", use_wandb=args.use_wandb)
    save_labels(args.tmp_dir, test_labels, mode="test", use_wandb=args.use_wandb)
    save_labels(
        args.tmp_dir, validation_labels, mode="validation", use_wandb=args.use_wandb
    )

    # =========== END =========== #
    # 如果启用了 wandb，则结束当前实验的记录过程，保存所有数据。
    if args.use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
