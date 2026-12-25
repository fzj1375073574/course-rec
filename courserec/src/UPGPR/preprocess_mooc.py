import os
import argparse
import pickle

import pandas as pd


def read_relations(dataset, file_name, new_column_names):
    # data/mooc/MOOCCube/relations
    file_path = os.path.join(dataset, file_name)
    print(f"Reading {file_path}")
    # 使用 Pandas 的 read_csv 函数读取文件，文件以制表符 (\t) 分隔，并且使用 new_column_names 提供的列名来命名 DataFrame 的列
    df = pd.read_csv(file_path, delimiter="\t", names=new_column_names)
    return df


def read_all_relations(dataset, relations, min_concept_count):
    dataframes = {}
    for relation in relations:
        df = read_relations(
            dataset,
            f"{relation}.json",
            relation.split("-"),
        )
        dataframes[relation] = df

    print(f"Removing concepts in less than {min_concept_count} courses")
    # 对 course-concept 关系进行过滤，删除参与课程少于指定数量的概念
    dataframes["course-concept"] = dataframes["course-concept"][
        dataframes["course-concept"].groupby("concept")["concept"].transform("size")
        > min_concept_count
    ]

    return dataframes


def get_enrolments(dataframes, min_user_count):
    print(f"Removing users enrolled in less than {min_user_count} courses")
    enrolments = dataframes["user-course"][
        # 判断 user-course 中的 course 是否出现在 school-course 中的 course 列里，意味着只保留那些已知的学校课程的数据
        dataframes["user-course"].course.isin(dataframes["school-course"].course)
    ]
    # 包含了所有已知的有效课程和注册信息
    enrolments = enrolments[
        # 筛选出那些注册课程数大于或等于 min_user_count 的用户
        enrolments.groupby("user")["user"].transform("size") >= min_user_count
    ]
    return enrolments


def get_all_entities(dataframes, enrolments):
    print(f"Extracting entities")
    # 用户、课程、老师、学校、概念
    entities = {}
    entities["users"] = enrolments.user.unique()
    entities["courses"] = enrolments.course.unique()
    entities["teachers"] = dataframes["teacher-course"][
        # 筛选出所有教授 entities["courses"] 中课程的教师。
        dataframes["teacher-course"].course.isin(entities["courses"])
    ].teacher.unique()

    # 将教师名称中的空格替换为下划线（例如 John Doe 替换为 John_Doe），并将修改后的名称回写到 entities["teachers"] 中
    for i, t in enumerate(entities["teachers"]):
        entities["teachers"][i] = t.replace(" ", "_")

    entities["schools"] = dataframes["school-course"][
        # 筛选出 entities["courses"] 这些课程的学校
        dataframes["school-course"].course.isin(entities["courses"])
    ].school.unique()

    # 提取所有的概念
    entities["concepts"] = dataframes["course-concept"].concept.unique()

    for entity in entities:
        print(f"Number of {entity}: {len(entities[entity])}")

    return entities


def save_entity(entity, file_name):
    with open(file_name, "w", encoding="utf-8") as f:
        out = "\n".join(entity)
        f.write(out)


def save_entities(save_dir, entities):
    for entity in entities:
        file_name = os.path.join(save_dir, f"{entity}.txt")
        save_entity(entities[entity], file_name)


# 将实体列表映射到一个字典，其中实体作为键，索引值作为值
def get_entity_to_idx(entity):
    entity_to_idx = {}
    for i, e in enumerate(entity):
        entity_to_idx[e] = i
    return entity_to_idx


def get_all_entities_to_idx(entities):
    entities_to_idx = {}
    for entity in entities:
        entities_to_idx[entity] = get_entity_to_idx(entities[entity])
    return entities_to_idx


def save_enrolments(save_dir, enrolments, entities_to_idx):
    # enr_by_user = {}
    out = []
    # 将user与课程进行对应，一个用户可以选择多个课程，一个课程可以被多个用户选择，映射成(用户索引值 课程索引值)这种形式
    for idx in enrolments.index:
        u = enrolments.user[idx]
        c = enrolments.course[idx]
        u_idx = entities_to_idx["users"][u]
        c_idx = entities_to_idx["courses"][c]
        # enr_by_user[u_idx] = enr_by_user.get(u_idx, []) + [c_idx]
        out.append(f"{u_idx} {c_idx}")

    file_name = os.path.join(save_dir, "enrolments.txt")
    with open(file_name, "w", encoding="utf-8") as f:
        out = "\n".join(out)
        f.write(out)

    # pkl_file_name = os.path.join(save_dir, "enrolments.pkl")
    # with open(pkl_file_name, "wb") as f:
    #     pickle.dump(enr_by_user, f)


def save_all_relations(save_dir, dataframes, entities, entities_to_idx):
    course_to_school = {}
    course_to_teachers = {}
    course_to_concepts = {}

    for idx in dataframes["school-course"].index:
        s = dataframes["school-course"].school[idx]
        c = dataframes["school-course"].course[idx]
        course_to_school[c] = s

    out = []
    for course in entities["courses"]:
        out.append(str(entities_to_idx["schools"][course_to_school[course]]))

    file_name = os.path.join(save_dir, "course_school.txt")
    with open(file_name, "w", encoding="utf-8") as f:
        out = "\n".join(out)
        f.write(out)

    for idx in dataframes["teacher-course"].index:
        t = dataframes["teacher-course"].teacher[idx]
        c = dataframes["teacher-course"].course[idx]
        t = t.replace(" ", "_")
        course_to_teachers[c] = course_to_teachers.get(c, []) + [t]

    out = []
    for course in entities["courses"]:
        ts = course_to_teachers.get(course, [])
        ts = [str(entities_to_idx["teachers"][t]) for t in ts]
        out.append(" ".join(ts))

    file_name = os.path.join(save_dir, "course_teachers.txt")
    with open(file_name, "w", encoding="utf-8") as f:
        out = "\n".join(out)
        f.write(out)

    for idx in dataframes["course-concept"].index:
        k = dataframes["course-concept"].concept[idx]
        c = dataframes["course-concept"].course[idx]
        course_to_concepts[c] = course_to_concepts.get(c, []) + [k]

    out = []

    for course in entities["courses"]:
        cs = course_to_concepts.get(course, [])
        cs = [str(entities_to_idx["concepts"][c]) for c in cs]
        out.append(" ".join(cs))

    file_name = os.path.join(save_dir, "course_concepts.txt")
    with open(file_name, "w", encoding="utf-8") as f:
        out = "\n".join(out)
        f.write(out)


def main():
    parser = argparse.ArgumentParser()
    # 数据集的路径，默认值为 "data/mooc/MOOCCube/relations"
    parser.add_argument("--dataset", type=str, default="data/mooc/MOOCCube/relations")
    # 保存处理后数据的目录，默认值为 "data/mooc/processed_files"
    parser.add_argument("--save_dir", type=str, default="data/mooc/processed_files")
    # 过滤掉概念出现次数小于该值的数据，默认为 10
    parser.add_argument("--min_concept_count", type=int, default=10)
    # 过滤掉用户参与次数小于该值的数据，默认为 10
    parser.add_argument("--min_user_count", type=int, default=10)

    # 解析命令行参数并返回一个对象，包含所有的参数和其对应的值。
    args = parser.parse_args()

    # 创建保存处理后数据的目录。exist_ok=True 表示如果目录已经存在，程序不会报错
    os.makedirs(args.save_dir, exist_ok=True)

    # 定义了4种关系类型：课程-概念、学校-课程、教师-课程、用户-课程，这些关系将在后续的数据处理中使用。
    relations = [
        "course-concept",
        "school-course",
        "teacher-course",
        "user-course",
    ]

    # 接收数据集路径、关系类型列表、最小概念数，并读取所有相关数据。返回的 dataframes 是一个包含各关系数据的 DataFrame 字典
    # 例如 键 'course-concept' 包含 ：
    # "course": ["course1", "course1", "course2"],
    # "concept": ["conceptA", "conceptB", "conceptA"]
    dataframes = read_all_relations(args.dataset, relations, args.min_concept_count)

    # 从 dataframes 中提取用户注册数据，并根据用户参与的课程数量过滤掉参与课程数小于 args.min_user_count 的用户
    enrolments = get_enrolments(dataframes, args.min_user_count)

    # 从 dataframes 和 enrolments 中提取所有相关的实体
    entities = get_all_entities(dataframes, enrolments)

    # 将提取的实体保存到 args.save_dir 指定的目录中 (data/mooc/processed_files)
    save_entities(args.save_dir, entities)

    # 将所有的实体映射到一个唯一的索引（例如，将每个实体映射为一个整数ID），通常用于后续模型训练时使用
    entities_to_idx = get_all_entities_to_idx(entities)

    # 将用户-课程数据保存到指定目录，并使用 entities_to_idx 将实体映射到索引
    save_enrolments(args.save_dir, enrolments, entities_to_idx)

    # 将剩下的三种关系数据保存到指定目录，并使用 entities_to_idx 将实体映射到索引
    save_all_relations(args.save_dir, dataframes, entities, entities_to_idx)


if __name__ == "__main__":
    main()
