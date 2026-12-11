import numpy as np
import logging
import datetime
import torch
import os
import pickle

# 加载模型权重
def load_model_weights(file_path, device):
    model_state = torch.load(file_path, map_location=device)
    # 将模型权重展开为一维向量
    weights = []
    for key in model_state:
        weights.append(model_state[key].flatten().cpu().numpy())  # 将张量转为CPU以便计算
    return np.concatenate(weights)


_BEIJING = datetime.timezone(datetime.timedelta(hours=8))


def beijing(*args):
    """把 POSIX 时间戳转成 UTC+8。不要对 datetime.now() 再加 8 小时（本机已是 CST 会多跳 8h）。"""
    sec = next((a for a in reversed(args) if isinstance(a, (int, float))), None)
    if sec is None:
        import time as _time
        sec = _time.time()
    return datetime.datetime.fromtimestamp(sec, _BEIJING).timetuple()


def _format_time_beijing(self, record, datefmt=None):
    dt = datetime.datetime.fromtimestamp(record.created, _BEIJING)
    if datefmt:
        return dt.strftime(datefmt)
    return dt.strftime('%Y-%m-%d %H:%M:%S') + ',%03d' % record.msecs


def install_beijing_logging():
    # 直接改 formatTime，避免 Formatter.converter 被绑成实例方法后把 Formatter 当时间戳。
    logging.Formatter.formatTime = _format_time_beijing
    logging.Formatter.converter = beijing


def fl_log_stem(args, task_id=None):
    tid = args.task_id if task_id is None else task_id
    return '{}_{}_{}_{}_{}_{}_{}_{}_{}_{}'.format(
        args.dataset, args.model, args.epochs, args.num_users, args.model,
        args.iid, args.frac, args.bs, args.lr, tid)


def fl_log_path(args, task_id=None, suffix=''):
    stem = fl_log_stem(args, task_id)
    if suffix:
        stem = '{}_{}'.format(stem, suffix)
    return os.path.join('./save/FL/log', stem + '.log')


def setup_file_logging(*paths):
    os.makedirs('./save/FL/log', exist_ok=True)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    fmt = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    existing = set()
    for h in root.handlers:
        fn = getattr(h, 'baseFilename', None)
        if fn:
            existing.add(os.path.abspath(fn))
    for path in paths:
        if not path:
            continue
        abs_path = os.path.abspath(path)
        os.makedirs(os.path.dirname(abs_path), exist_ok=True)
        if abs_path in existing:
            continue
        fh = logging.FileHandler(abs_path, mode='a', encoding='utf-8')
        fh.setFormatter(fmt)
        fh.setLevel(logging.INFO)
        root.addHandler(fh)
        existing.add(abs_path)


# 求标准偏差
def get_bias(type, list, args):
    avg_list = sum(list) / len(list)  
    bias_list = 0
   
    for i in list:
        bias_list += (i - avg_list)**2
        
    bias_list = np.sqrt(bias_list / len(list))
   
    logging.info(f'The {type} of the {args.dataset}: {avg_list:.6f} ± {bias_list:.6f}.')



# 保存
def save_info(group_dict, path, args, i):
    os.makedirs(path, exist_ok=True)
    f = open(path + args.dataset + '_' + args.model + '_' + str(args.epochs) + '_' + str(args.num_users) + '_' + str(args.frac) + '_' + args.task_id + str(i) + '.txt', 'w+')
    f.write(str(group_dict))
    f.close()

def save_models(group_dict, path, args, i):
    file_name = f"{path}{args.dataset}_{args.model}_{args.epochs}_{args.num_users}_{args.frac}_{args.task_id}_{i}.pkl"

    os.makedirs(path, exist_ok=True)

    # 使用 pickle 保存数据
    with open(file_name, 'wb') as f:
        pickle.dump(group_dict, f)
    print(f"全局模型已保存到: {file_name}")


def load_models(path, args, i, task_id):
    file_name = f"{path}{args.dataset}_{args.model}_{args.epochs}_{args.num_users}_{args.frac}_{task_id}_{i}.pkl"

    if not os.path.exists(file_name):
        print(f"文件 {file_name} 不存在")
        return None

    # 使用 pickle 加载数据
    with open(file_name, 'rb') as f:
        group_dict = pickle.load(f)

    return group_dict


# 读取
def read_info(path, args, i):
    f = open(path + args.dataset + '_' + args.model + '_' + str(args.epochs) + '_' + str(args.num_users) + '_' + str(args.frac) + '_' + str(args.num_groups) + '_' + str(args.num_models) + '_' + str(args.alpha) + '_' + args.task_id + str(i) + '.txt', 'r+') 
    line = f.readline()
    res = ast.literal_eval(line)
    f.close()
    return res