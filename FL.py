#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import copy
import numpy as np
from torchvision import datasets, transforms
from transformers import BertTokenizer, BertModel
from torch.utils.data import DataLoader
import torchvision.models as models
import torch
import logging
import time
import pandas as pd
import gc
import os
import sys

from utils.CKA import compute_linear_CKA
from utils.sim_round import parse_sim_kinds, make_probe, cosine_state_dicts, round_sim_stats, save_sim_hist
from utils.online_filter import keep_highest_mean_cluster, inject_free_riders, save_filter_hist

from utils.sampling import mnist_iid, cifar_iid, split_noniid, partition_stats
from utils.options import args_parser
from models.Update import LocalUpdate, split_dataframe, LocalUpdate_text
from models.Nets import MLP, CNNMnist, CNNCifar, resnet18, resnet101, resnet50, AlexNet, AllConvNet, MLPAdult, BertClassifier
from models.Fed import FedAvg
from models.robust_agg import aggregate, flatten_delta
from models.test import test_img, test_tabular, test_text
from models.Update import DatasetSplit, Adult_dataloader, load_tensor, Celeba_Dataset
from utils.info import get_bias, save_info, save_models, fl_log_path, setup_file_logging
from utils.poison import select_malicious_users


def _state_cpu(state_dict):
    return {k: v.detach().to('cpu').contiguous() for k, v in state_dict.items()}


if __name__ == '__main__':
    # parse args
    args = args_parser()
    if torch.cuda.is_available() and args.gpu != -1:
        args.device = torch.device('cuda:{}'.format(args.gpu))
    elif args.gpu != -1 and hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        args.device = torch.device('mps')
    else:
        args.device = torch.device('cpu')
    setup_file_logging(fl_log_path(args))
    def _excepthook(exc_type, exc, tb):
        logging.exception('Uncaught exception', exc_info=(exc_type, exc, tb))
        sys.__excepthook__(exc_type, exc, tb)
    sys.excepthook = _excepthook

    global_acc = [0 for j in range(args.num_run)]
    global_loss = [0 for j in range(args.num_run)]
    all_time = [0 for j in range(args.num_run)]
    # CKA_time = [0 for j in range(args.num_run)]
    agg = [0 for j in range(args.num_run)]

    for i in range(args.num_run):
        start = time.time()

        # load dataset and split users
        if args.dataset == 'mnist':
            trans_mnist = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
            dataset_train = datasets.MNIST('../data/mnist/', train=True, download=True, transform=trans_mnist)
            dataset_test = datasets.MNIST('../data/mnist/', train=False, download=True, transform=trans_mnist)
            # sample users
            if args.iid:
                dict_users = mnist_iid(dataset_train, args.num_users)
            else:
                dict_users = split_noniid(dataset_train, args.num_users, alpha=getattr(args, "noniid_alpha", 0) or 0, seed=args.seed + i)
        elif args.dataset == 'cifar':
            from utils.dataset import cifar_train_transform, cifar_test_transform
            dataset_train = datasets.CIFAR10('../data/cifar', train=True, download=True, transform=cifar_train_transform())
            dataset_test = datasets.CIFAR10('../data/cifar', train=False, download=True, transform=cifar_test_transform())
            if args.iid:
                dict_users = cifar_iid(dataset_train, args.num_users)
            else:
                dict_users = split_noniid(dataset_train, args.num_users, alpha=getattr(args, "noniid_alpha", 0) or 0, seed=args.seed + i)
            if not args.iid:
                st = partition_stats(dataset_train, dict_users)
                logging.info('CIFAR Non-IID alpha={} sizes min/mean/max={}/{:.1f}/{} classes/client={:.2f}'.format(
                    getattr(args, 'noniid_alpha', 0), st['size_min'], st['size_mean'], st['size_max'],
                    st['classes_per_client_mean']))
                for line in st['preview']:
                    logging.info('  ' + line)
        # elif args.dataset == 'cifar' and args.model == 'alexnet':
        #     trans_cifar = transforms.Compose([  
        #         transforms.Resize((32, 32)),  
        #         transforms.ToTensor(),  
        #         transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  
        #     ])
        #     # trans_cifar = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
        #     dataset_train = datasets.CIFAR10('../data/cifar', train=True, download=True, transform=trans_cifar)
        #     dataset_test = datasets.CIFAR10('../data/cifar', train=False, download=True, transform=trans_cifar)
        #     if args.iid:
        #         dict_users = cifar_iid(dataset_train, args.num_users)
        #     else:
        #         exit('Error: only consider IID setting in CIFAR10')
        elif args.dataset == 'adult' and args.model == 'mlp':
            from utils.download import ensure_adult
            train_p, test_p = ensure_adult()
            train = load_tensor(train_p)
            test = load_tensor(test_p)
            
            dataset_train = Adult_dataloader(train)
            dataset_test = Adult_dataloader(test)
            args.num_classes = 2
        
            if args.iid:
                dict_users = mnist_iid(dataset_train, args.num_users)
            else:
                dict_users = split_noniid(dataset_train, args.num_users, alpha=getattr(args, "noniid_alpha", 0) or 0, seed=args.seed + i)
        elif args.dataset == 'Covid':
            train_data_transforms = transforms.Compose([
                transforms.Resize
                ((224, 224)), # 缩放
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5],
                                    [0.5, 0.5, 0.5])])
        
            train_data_dir = '/home/notebook/data/group/privacy/research/Covid/'
        
            data_train = datasets.ImageFolder(train_data_dir, transform=train_data_transforms)
            data_test = datasets.ImageFolder(train_data_dir, transform=train_data_transforms)
        
            test_size = 300
            logging.info(len(data_train))
            train_size = len(data_train) - test_size
            dataset_train, dataset_test = torch.utils.data.random_split(data_train, [train_size, test_size])
            # val_ds = test_ds
            
            if args.iid:
                dict_users = mnist_iid(dataset_train, args.num_users)
            else:
                dict_users = split_noniid(dataset_train, args.num_users, alpha=getattr(args, "noniid_alpha", 0) or 0, seed=args.seed + i)
        elif args.dataset == 'celeba':
            # celeba_transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
            # celeba_transform = transforms.Compose([transforms.CenterCrop((178, 178)), transforms.Resize((128, 128)), transforms.ToTensor()])
            celeba_transform=transforms.Compose([
                                        transforms.Resize((224, 224)),  # 调整图像尺寸为 224x224
                                        transforms.ToTensor(),  # 将图像转换为张量
                                        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])])  # 标准化图像张量  
            
            # dataset_train = datasets.CelebA(root='/home/notebook/data/group/privacy/research', split='train', transform=celeba_transform, download=False)
            # dataset_valid = datasets.CelebA(root='/home/notebook/data/group/privacy/research', split='valid', transform=celeba_transform, download=False)
            # dataset_test = datasets.CelebA(root='/home/notebook/data/group/privacy/research', split='test', transform=celeba_transform, download=False)
        
            img_dir='/home/notebook/data/group/privacy/research/celeba/img_align_celeba'
            data_train = Celeba_Dataset('/home/notebook/data/group/privacy/research/celeba/celeba-gender-train.csv', img_dir, transform=celeba_transform)           
            dataset_train, _ = torch.utils.data.random_split(data_train, [int(len(data_train)*0.6), len(data_train)-int(len(data_train)*0.6)])
            # dataset_valid = Celeba_Dataset('/home/notebook/data/group/privacy/research/celeba/celeba-gender-valid.csv', img_dir, transform=celeba_transform)
            data_test = Celeba_Dataset('/home/notebook/data/group/privacy/research/celeba/celeba-gender-test.csv', img_dir, transform=celeba_transform)
            dataset_test, _ = torch.utils.data.random_split(data_test, [int(len(data_test)*0.6), len(data_test)-int(len(data_test)*0.6)])
            if args.iid:
                dict_users = mnist_iid(dataset_train, args.num_users)
            else:
                dict_users = split_noniid(dataset_train, args.num_users, alpha=getattr(args, "noniid_alpha", 0) or 0, seed=args.seed + i)
        elif args.dataset in ('thucnews', 'ag_news'):
            from utils.download import load_ag_news_frames, ensure_bert, TokenizedTextDataset
            from transformers import BertTokenizer
            df_train, df_test = load_ag_news_frames()
            bert_dir = ensure_bert()
            tokenizer = BertTokenizer.from_pretrained(bert_dir)
            dataset_train = TokenizedTextDataset(df_train, tokenizer, max_length=128)
            dataset_test = TokenizedTextDataset(df_test, tokenizer, max_length=128)
            args.num_classes = int(dataset_train.targets.max().item()) + 1
            unique_labels = list(range(args.num_classes))
            if args.iid:
                dict_users = mnist_iid(dataset_train, args.num_users)
            else:
                dict_users = split_noniid(dataset_train, args.num_users, alpha=getattr(args, "noniid_alpha", 0) or 0, seed=args.seed + i)
            logging.info('AG News (THUCNews replacement) classes={}, train={}'.format(
                args.num_classes, len(dataset_train)))
        else:
            exit('Error: unrecognized dataset')
        if args.dataset not in ('thucnews', 'ag_news'):
            img_size = dataset_train[0][0].shape
        else:
            img_size = None

        malicious_users = set(
            select_malicious_users(args.num_users, args.poison_fraction, args.seed + i * 17).tolist()
        )
        os.makedirs('./save/FL/malicious/', exist_ok=True)
        with open('./save/FL/malicious/{}_{}.txt'.format(args.task_id, i), 'w') as f:
            f.write(str(sorted(malicious_users)))
        logging.info('iid={}, poison_fraction={}, malicious clients: {} / {}'.format(
            args.iid, args.poison_fraction, len(malicious_users), args.num_users))
        logging.info('malicious user ids: {}'.format(sorted(malicious_users)))

        # build model
        if args.model == 'cnn' and args.dataset == 'cifar':
            net_glob = CNNCifar(args=args).to(args.device)
        elif args.model == 'cnn' and args.dataset == 'mnist':
            net_glob = CNNMnist(args=args).to(args.device)
        elif args.model == 'resnet18' and args.dataset == 'cifar':
            net_glob = resnet18(10, False).to(args.device)
        elif args.model == 'mlp' and args.dataset == 'adult':
            dim_in = int(dataset_train[0][0].shape[0])
            net_glob = MLPAdult(dim_in=dim_in).to(args.device)
        elif args.model == 'alexnet' and args.dataset == 'cifar':
            net_glob = AlexNet(10).to(args.device)  
        elif args.model == 'mlp':
            len_in = 1
            for x in img_size:
                len_in *= x
            net_glob = MLP(dim_in=len_in, dim_hidden=200, dim_out=args.num_classes).to(args.device)
        elif args.model == 'resnet101' and args.dataset == 'Covid':
            net_glob = resnet101(3, False).to(args.device)
        elif args.model == 'resnet101' and args.dataset == 'celeba':
            net_glob = resnet101(2, False).to(args.device)
        elif args.model == 'resnet50' and args.dataset == 'celeba':
            net_glob = resnet50(2, False).to(args.device)
        elif args.model == 'bert-base-uncased' and args.dataset in ('thucnews', 'ag_news'):
            from utils.download import load_bert_backbone
            bert = load_bert_backbone()
            net_glob = BertClassifier(bert, args.num_classes).to(args.device)

            # 加载预训练的 ResNet-101 模型  
            # net_glob = models.resnet101(pretrained=True)  
      
            # 获取最后一层全连接层  
            # fc_in_features = net_glob.fc.in_features  
            # 修改全连接层的输出维度  
            # num_attributes = 1  # 二分类任务，所以输出维度为 1  
            # net_glob.fc = torch.nn.Linear(fc_in_features, num_attributes)
        elif args.model == 'AllConvNet' and args.dataset == 'cifar':
            net_glob = AllConvNet(args.num_channels, args.num_classes).to(args.device)
        else:
            exit('Error: unrecognized model')
        logging.info(net_glob)
        net_glob.train()

        # copy weights onto CPU so FedAvg / early-stop deepcopy never clone MPS tensors
        w_glob = _state_cpu(net_glob.state_dict())

        # training
        loss_train, acc_train1 = [], []
        local_model_each_epoch = [] # 保存每个epoch的本地模型，二维数组
        global_model_each_epoch = [] # 保存每个epoch的全局模型，一维数组
        w_locals = {}
        acc = []
        loss1 = []
        acc_train, loss_train1 = 0, 0
        acc_test, loss_test = 0, 0
        test_time = 0
        agg_time = 0
        best_acc = -1.0
        best_round = -1
        best_w_glob = {k: v.clone() for k, v in w_glob.items()}
        best_locals = None
        es_wait = 0
        sim_kinds = parse_sim_kinds(getattr(args, 'sim_every_round', '') or '')
        sim_hist = {k: [] for k in sim_kinds}
        filter_kind = (getattr(args, 'online_filter', '') or '').strip()
        filter_warmup = int(getattr(args, 'filter_warmup', 5) or 0)
        train_fr = float(getattr(args, 'train_free_rider', 0) or 0)
        filter_hist = []
        agg_method = (getattr(args, 'aggregation', 'fedavg') or 'fedavg').strip().lower()
        if filter_kind and agg_method != 'fedavg':
            logging.warning(
                'online_filter=%s ignores aggregation=%s; using FedAvg on filtered clients',
                filter_kind, agg_method)
        logging.info('aggregation={} poison_fraction={}'.format(agg_method, args.poison_fraction))
        root_idxs = None
        if agg_method == 'fltrust':
            n_root = min(int(getattr(args, 'fltrust_root_size', 512)), len(dataset_test))
            root_idxs = list(range(n_root))
            logging.info('FLTrust root proxy set: %d samples from test split', n_root)
        best_round_users = []
        last_round_users = []
        cka_probe = None
        need_cka = ('CKA' in sim_kinds) or (filter_kind == 'CKA')
        if need_cka:
            cka_probe = make_probe(args, dataset_test)
            logging.info('CKA probe cached (sim_every_round={} online_filter={})'.format(
                sim_kinds, filter_kind or 'off'))
        elif sim_kinds or filter_kind:
            logging.info('sim_every_round={} online_filter={}'.format(sim_kinds, filter_kind or 'off'))
        if train_fr > 0:
            logging.info('train_free_rider={} noise_level={}'.format(train_fr, args.noise_level))
        # cka_time1 = 0
        # if args.all_clients:
        #     logging.info("Aggregation over all clients")
        #     w_locals = [w_glob for i in range(args.num_users)]

        for iter in range(args.epochs):
            net_glob.train()
            loss_locals = []
            if not args.all_clients:
                w_locals = []
            m = max(int(args.frac * args.num_users), 1)
            idxs_users = np.random.choice(range(args.num_users), m, replace=False)
            last_round_users = [int(x) for x in idxs_users]
            for idx in idxs_users:
                if args.dataset in ('thucnews', 'ag_news'):
                    local = LocalUpdate_text(
                        args, dataset_train, idxs=dict_users[idx],
                        is_malicious=(idx in malicious_users),
                        poison_seed=args.seed + i * 10007 + int(idx),
                    )
                else:
                    local = LocalUpdate(
                        args=args,
                        dataset=dataset_train,
                        idxs=dict_users[idx],
                        is_malicious=(idx in malicious_users),
                        poison_seed=args.seed + i * 10007 + int(idx),
                    )
                if args.model == 'bert-base-uncased':
                    # One BERT on device: train in place, then restore the global weights.
                    w, loss = local.train(net=net_glob)
                    w = _state_cpu(w)
                    net_glob.load_state_dict(w_glob)
                    net_glob.to(args.device)
                else:
                    local_net = copy.deepcopy(net_glob).to(args.device)
                    w, loss = local.train(net=local_net)
                    w = _state_cpu(w)
                    del local_net
                gc.collect()
                if args.device.type == 'mps':
                    torch.mps.empty_cache()

                if args.all_clients:
                    w_locals[idx] = w
                else:
                    w_locals.append(w)
                loss_locals.append(loss)
            if train_fr > 0 and len(w_locals) > 1:
                fr_gen = torch.Generator()
                fr_gen.manual_seed(int(args.seed) + 10007 * (i + 1) + iter)
                fr_rng = np.random.RandomState(int(args.seed) + 17 * (i + 1) + iter)
                w_locals, fr_ids = inject_free_riders(
                    w_locals, w_glob, train_fr, args.noise_level, fr_rng, fr_gen)
                logging.info('Round {:3d} injected free-riders slot_ids={}'.format(iter, fr_ids))

            kept_locals = w_locals
            if filter_kind and iter >= filter_warmup and len(w_locals) >= 2:
                t_f0 = time.time()
                if filter_kind == 'cosine':
                    scores = cosine_state_dicts(w_locals, w_glob)
                elif filter_kind == 'CKA':
                    scores = compute_linear_CKA(args, w_locals, w_glob, cka_probe)
                else:
                    raise ValueError('Unknown online_filter: {}'.format(filter_kind))
                mask, labels = keep_highest_mean_cluster(scores, args.n_clusters)
                kept_locals = [w for w, keep in zip(w_locals, mask) if keep]
                if not kept_locals:
                    kept_locals = w_locals
                t_f1 = time.time()
                rec = {
                    'round': int(iter),
                    'n': int(len(w_locals)),
                    'n_kept': int(len(kept_locals)),
                    'n_dropped': int(len(w_locals) - len(kept_locals)),
                    'labels': [int(x) for x in labels],
                    'scores': [float(x) for x in np.asarray(scores).reshape(-1)],
                    'users': [int(u) for u in idxs_users],
                    'time': float(t_f1 - t_f0),
                }
                filter_hist.append(rec)
                logging.info(
                    'Round {:3d} online_filter={} kept={}/{} dropped={} time={:.4f}s scores_min={:.4f} max={:.4f}'.format(
                        iter, filter_kind, rec['n_kept'], rec['n'], rec['n_dropped'],
                        rec['time'], float(np.min(scores)), float(np.max(scores))))
                if args.device.type == 'mps':
                    torch.mps.empty_cache()
            elif filter_kind:
                logging.info('Round {:3d} online_filter={} skipped (warmup or n<2)'.format(iter, filter_kind))

            if args.save_last_only:
                local_model_each_epoch = [kept_locals]
            else:
                local_model_each_epoch.append(kept_locals)

            # update global weights
            time1 = time.time()
            if filter_kind:
                w_glob = FedAvg(kept_locals)
            else:
                root_direction = None
                if agg_method == 'fltrust':
                    if args.dataset in ('thucnews', 'ag_news'):
                        net_root = copy.deepcopy(net_glob).to(args.device)
                        lu = LocalUpdate_text(args, dataset_test, idxs=root_idxs)
                        w_root, _ = lu.train(net=net_root)
                    else:
                        net_root = copy.deepcopy(net_glob).to(args.device)
                        lu = LocalUpdate(args, dataset=dataset_test, idxs=root_idxs)
                        w_root, _ = lu.train(net=net_root)
                        del net_root
                    root_direction = flatten_delta(_state_cpu(w_root), w_glob)
                w_glob = aggregate(agg_method, w_glob, w_locals, args, root_direction=root_direction)
                w_glob = _state_cpu(w_glob)
            time2 = time.time()
            agg_time += (time2 - time1)

            if args.save_last_only:
                global_model_each_epoch = [w_glob]
            else:
                global_model_each_epoch.append(w_glob)
            net_glob.load_state_dict(w_glob)
            net_glob.to(args.device)

            if sim_kinds:
                for kind in sim_kinds:
                    t_sim0 = time.time()
                    if kind == 'cosine':
                        scores = cosine_state_dicts(w_locals, w_glob)
                    elif kind == 'CKA':
                        scores = compute_linear_CKA(args, w_locals, w_glob, cka_probe)
                    else:
                        raise ValueError('Unknown sim_every_round type: {}'.format(kind))
                    t_sim1 = time.time()
                    rec = round_sim_stats(scores, t_sim1 - t_sim0, iter, idxs_users)
                    sim_hist[kind].append(rec)
                    logging.info(
                        'Round {:3d} {} sim: n={} mean={:.4f} min={:.4f} max={:.4f} time={:.4f}s'.format(
                            iter, kind, rec['n'], rec['mean'], rec['min'], rec['max'], rec['time']))
                    if args.device.type == 'mps':
                        torch.mps.empty_cache()

            ldr_train_new = DataLoader(DatasetSplit(dataset_train, dict_users[0]), batch_size=args.local_bs, shuffle=True)
            # for images, labels in ldr_train_new:
            #     sample_train_data_local = images.to(args.device)
            #     break
            # net_glob.load_state_dict(w_glob)
            # file_name1 = f"res/glob_round_{iter}.pth"
            # torch.save(w_glob, file_name1)
            # baseline_model = net_glob
            # local_models = []
            # for i in range(m):
            #     model_new = copy.deepcopy(net_glob)
            #     model_new.load_state_dict(w_locals[i])
            #     local_models.append(model_new)
            #     file_name2 = f"res/client_{i}_round_{iter}.pth"
            #     torch.save(w_locals[i], file_name2)
            # CKA_compute_time_start = time.time()
            # similarities = compute_linear_CKA(baseline_model, local_models, sample_train_data_local)
            # CKA_compute_time_end = time.time()
            # cka_time1 += (CKA_compute_time_end - CKA_compute_time_start)

            # logging.info(f"sim value:{similarities}")

            # logging loss
            loss_avg = sum(loss_locals) / len(loss_locals)
            logging.info('Round {:3d}, Average loss {:.3f}'.format(iter, loss_avg))
            loss_train.append(loss_avg)

            start1 = time.time()
            if args.dataset == 'adult':
                acc_train, loss_train1 = test_tabular(net_glob, dataset_train, args)
                acc_test, loss_test = test_tabular(net_glob, dataset_test, args)
                logging.info(f'[Train] loss: {loss_train1:6.6f} | acc: {acc_train:6.6f}.')
                logging.info(f'[Test ] loss: {loss_test:6.6f} | acc: {acc_test:6.6f}.')
            elif args.dataset in ('imdb', 'thucnews', 'ag_news'):
                acc_train, loss_train1 = 0, 0
                acc_test, loss_test = test_text(net_glob, dataset_test, args)
                logging.info(f'[Test ] loss: {loss_test:6.6f} | acc: {acc_test:6.6f}.')
            else:
                # CIFAR train set uses random crop/flip; skip it each round (slow + noisy).
                # Reported metric is test acc; train acc is filled on the final eval below.
                if args.dataset == 'cifar':
                    acc_train, loss_train1 = 0, 0
                    acc_test, loss_test = test_img(net_glob, dataset_test, args)
                    logging.info(f'[Test ] loss: {loss_test:6.6f} | acc: {acc_test:6.6f}.')
                else:
                    acc_train, loss_train1 = test_img(net_glob, dataset_train, args)
                    acc_test, loss_test = test_img(net_glob, dataset_test, args)
                    logging.info(f'[Train] loss: {loss_train1:6.6f} | acc: {acc_train:6.6f}.')
                    logging.info(f'[Test ] loss: {loss_test:6.6f} | acc: {acc_test:6.6f}.')
            end1 = time.time()
            test_time += (end1 - start1)

            loss1.append(loss_test)
            acc.append(acc_test)
            acc_train1.append(acc_train)

            acc_now = acc_test.item() if torch.is_tensor(acc_test) else float(acc_test)
            if acc_now > best_acc + args.min_delta:
                best_acc = acc_now
                best_round = iter
                best_w_glob = w_glob
                best_locals = kept_locals
                best_round_users = list(last_round_users)
                es_wait = 0
            else:
                es_wait += 1
            if args.stopping_rounds > 0:
                logging.info(
                    'EarlyStopping: wait {}/{} (best test acc {:.4f} @ round {})'.format(
                        es_wait, args.stopping_rounds, best_acc, best_round))
                if (iter + 1) >= args.min_epochs and es_wait >= args.stopping_rounds:
                    logging.info(
                        'Early stopping at round {}, restore best test acc {:.4f} from round {}'.format(
                            iter, best_acc, best_round))
                    if not args.save_last_only:
                        keep = best_round + 1
                        local_model_each_epoch = local_model_each_epoch[:keep]
                        global_model_each_epoch = global_model_each_epoch[:keep]
                        loss_train = loss_train[:keep]
                        loss1 = loss1[:keep]
                        acc = acc[:keep]
                        acc_train1 = acc_train1[:keep]
                    net_glob.load_state_dict(best_w_glob)
                    w_glob = best_w_glob
                    break
        if args.save_last_only:
            local_model_each_epoch = [best_locals if best_locals is not None else w_locals]
            global_model_each_epoch = [best_w_glob]
            net_glob.load_state_dict(best_w_glob)
            w_glob = best_w_glob
            logging.info('save_last_only: kept best round {} acc {:.4f}'.format(best_round, best_acc))
        for kind, rows in sim_hist.items():
            path = save_sim_hist(args, i, kind, best_round, rows)
            logging.info('saved every-round {} trajectory: {} ({} rounds, best_round={})'.format(
                kind, path, len(rows), best_round))
        if filter_hist:
            fpath = save_filter_hist(args, i, filter_hist)
            logging.info('saved online_filter trajectory: {} ({} rounds)'.format(fpath, len(filter_hist)))
        end = time.time()
        all_time[i] = (end-start-test_time)
        agg[i] = agg_time
        # CKA_time[i] = cka_time1 / args.epochs
        # logging.info(f"num_run:{i}, CKA time:{CKA_time[i]}")

        # plot loss curve
        plt.figure()
        plt.plot(range(len(loss_train)), loss_train)
        plt.ylabel('train_loss')
        plt.savefig('./save/fed_{}_{}_{}_C{}_iid{}.png'.format(args.dataset, args.model, args.epochs, args.frac, args.iid))

        # save accuracy, loss, models
        save_info(loss_train, './save/FL/train_loss/', args, i)
        save_info(loss1, './save/FL/test_loss/', args, i)
        save_info(acc, './save/FL/acc/', args, i)
        save_info(acc_train1, './save/FL/acc_train1/', args, i)
        # save_info(CKA_time, './save/FL/CKA_time/', args, i)
        save_models(local_model_each_epoch, './save/FL/local_models/', args, i) # 保存每个epoch的所有本地模型
        save_models(global_model_each_epoch, './save/FL/global_models/', args, i) # 保存每个epoch的所有全局模型
        os.makedirs('./save/FL/round_users', exist_ok=True)
        ru = best_round_users if best_round_users else last_round_users
        ru_path = './save/FL/round_users/{}_{}.json'.format(args.task_id, i)
        with open(ru_path, 'w', encoding='utf-8') as ru_f:
            import json as _json
            _json.dump({'best_round': int(best_round), 'users': ru}, ru_f)
        logging.info('saved round participant ids: {}'.format(ru_path))

        # testing
        net_glob.eval()
        
        logging.info('----------------------Test Model----------------------')
        if args.dataset == 'adult':
            acc_train, loss_train1 = test_tabular(net_glob, dataset_train, args)
            acc_test, loss_test = test_tabular(net_glob, dataset_test, args)
            logging.info(f'[Train] loss: {loss_train1:6.6f} | acc: {acc_train:6.6f}.')
            logging.info(f'[Test ] loss: {loss_test:6.6f} | acc: {acc_test:6.6f} .')
        elif args.dataset in ('imdb', 'thucnews', 'ag_news'):
            acc_train, loss_train1 = 0, 0
            acc_test, loss_test = test_text(net_glob, dataset_test, args)
            logging.info(f'[Test ] loss: {loss_test:6.6f} | acc: {acc_test:6.6f} .')
        else:
            acc_train, loss_train1 = test_img(net_glob, dataset_train, args)
            acc_test, loss_test = test_img(net_glob, dataset_test, args)
            logging.info(f'[Train] loss: {loss_train1:6.6f} | acc: {acc_train:6.6f}.')
            logging.info(f'[Test ] loss: {loss_test:6.6f} | acc: {acc_test:6.6f} .')

        logging.info("Training accuracy: {:.3f}".format(acc_train))
        logging.info("Testing accuracy: {:.3f}".format(acc_test))

        global_acc[i] = acc_test
        global_loss[i] = loss_test

        
        logging.info("time is: {:.3f}".format(all_time[i]))

    logging.info(f'accuracy: {global_acc}')
    logging.info(f'loss: {global_loss}')
    logging.info(f'time: {all_time}')
    get_bias('accuracy', global_acc, args)
    get_bias('loss', global_loss, args)
    get_bias('time', all_time, args)
    get_bias('agg_time', agg, args)
    # get_bias('cka_time', CKA_time, args)

