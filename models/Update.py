#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6

import torch
from torch import nn, autograd
from torch.utils.data import DataLoader, Dataset, TensorDataset
from transformers import BertTokenizer, BertModel
from torch.optim import Adam
import numpy as np
import random
from sklearn import metrics
import pandas as pd
from PIL import Image
import os
from utils.poison import build_label_flip_map
import gc


class DatasetSplit(Dataset):
    def __init__(self, dataset, idxs, poisoned_labels=None):
        self.dataset = dataset
        self.idxs = list(idxs)
        self.poisoned_labels = poisoned_labels

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, item):
        index = int(self.idxs[item])
        sample = self.dataset[index]
        if isinstance(sample, (tuple, list)) and len(sample) == 3:
            x1, x2, label = sample
            if self.poisoned_labels is not None and index in self.poisoned_labels:
                flipped = self.poisoned_labels[index]
                label = label.new_tensor(flipped) if torch.is_tensor(label) else flipped
            return x1, x2, label
        image, label = sample
        if self.poisoned_labels is not None and index in self.poisoned_labels:
            flipped = self.poisoned_labels[index]
            if torch.is_tensor(label):
                label = label.new_tensor(flipped)
            else:
                label = flipped
        return image, label


class LocalUpdate(object):
    def __init__(self, args, dataset=None, idxs=None, is_malicious=False, poison_seed=0):
        self.args = args
        if args.dataset == 'adult':
            self.loss_func = nn.BCEWithLogitsLoss()
        else:
            self.loss_func = nn.CrossEntropyLoss()
        self.selected_clients = []

        poisoned_labels = None
        if is_malicious:
            poisoned_labels = build_label_flip_map(dataset, idxs, args.num_classes, poison_seed)
        # CUDA 下用多进程加载；MPS/CPU 用主进程，避免 macOS 上 worker 卡死。
        num_workers = 4 if getattr(getattr(args, 'device', None), 'type', None) == 'cuda' else 0
        self.ldr_train = DataLoader(
            DatasetSplit(dataset, idxs, poisoned_labels=poisoned_labels),
            batch_size=self.args.local_bs,
            shuffle=True,
            num_workers=num_workers,
        )

    def train(self, net):
        net.train()
        # train and update
        optimizer = torch.optim.SGD(
            net.parameters(), lr=self.args.lr, momentum=self.args.momentum,
            weight_decay=getattr(self.args, 'weight_decay', 0.0))

        epoch_loss = []
        for iter in range(self.args.local_ep):
            batch_loss = []
            for batch_idx, (images, labels) in enumerate(self.ldr_train):
                images, labels = images.to(self.args.device), labels.to(self.args.device)
                net.zero_grad()
                # log_probs, x = net(images)
                # import pdb
                # pdb.set_trace()
                log_probs = net(images)

                # python debug
                # if self.args.dataset == 'Covid':
                    # log_probs = torch.Tensor(log_probs)
                loss = self.loss_func(log_probs, labels)
                loss.backward()
                if getattr(self.args, 'model', '') in ('resnet18', 'resnet50', 'resnet101'):
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
                optimizer.step()
                if self.args.verbose and batch_idx % 10 == 0:
                    print('Update Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                        iter, batch_idx * len(images), len(self.ldr_train.dataset),
                               100. * batch_idx / len(self.ldr_train), loss.item()))
                batch_loss.append(loss.item())
            epoch_loss.append(sum(batch_loss)/len(batch_loss))
        return net.state_dict(), sum(epoch_loss) / len(epoch_loss)



def load_tensor(filename):
    arr = np.load(filename)
    if filename.endswith(".npz"):
        arr = arr["arr_0"]
    tensor = torch.tensor(arr)
    return tensor


def Adult_dataloader(dataset):
    data, targets = dataset[:, :-1], dataset[:, -1]
    data = data.float()
    targets = targets.float()
    datasets = TensorDataset(data, targets)
    return datasets

class Celeba_Dataset(Dataset):
    """Custom Dataset for loading CelebA face images"""

    def __init__(self, csv_path, img_dir, transform=None):

        df = pd.read_csv(csv_path, index_col=0)#index_col=0 ：表示将第一列设置为index值
        self.img_dir = img_dir #图片所在的文件夹
        self.csv_path = csv_path #性别对应图片的关系
        self.img_names = df.index.values #such as：list_img[] = [XXXX.jpg]
        self.y = df['Male'].values      # such as:list[]=[0 or 1]
        self.transform = transform

    def __getitem__(self, index):
        img = Image.open(os.path.join(self.img_dir,self.img_names[index]))
        if self.transform is not None:
            img = self.transform(img)

        label = self.y[index]
        return img, label

    def __len__(self):
        return self.y.shape[0]


def split_dataframe(df, n):
    s = int(len(df) / n)
    shuffled = df.sample(frac=1)
    splits = []

    for i in range(n):
        if i != n - 1:
            splits.append(shuffled.iloc[i * s:(i + 1) * s])
        else:
            splits.append(shuffled.iloc[i * s:])

    del s, shuffled
    gc.collect()
    torch.cuda.empty_cache()

    return splits


class thucnews(torch.utils.data.Dataset):
    def __init__(self, df, tokenizer):
        self.labels = [label for label in df['Labels']]
        self.texts = df['Body'].tolist()  # 将文本数据转换为列表
        self.tokenized_texts = tokenizer(self.texts, padding='max_length', max_length=512, truncation=True,
                                         return_tensors="pt")

    def classes(self):
        return self.labels

    def __len__(self):
        return len(self.labels)

    def get_batch_labels(self, idx):
        # Fetch a batch of labels
        return np.array(self.labels[idx])

    def get_batch_texts(self, idx):
        # Fetch a batch of inputs
        return self.texts[idx]

    def __getitem__(self, idx):
        input_ids = self.tokenized_texts['input_ids'][idx]
        attention_mask = self.tokenized_texts['attention_mask'][idx]
        label = self.labels[idx]
        return input_ids, attention_mask, label


class LocalUpdate_text(object):
    def __init__(self, args, dataset, idxs=None, is_malicious=False, poison_seed=0):
        self.args = args
        self.criterion = nn.CrossEntropyLoss()
        poisoned_labels = None
        if is_malicious:
            poisoned_labels = build_label_flip_map(dataset, idxs, args.num_classes, poison_seed)
        num_workers = 4 if getattr(getattr(args, 'device', None), 'type', None) == 'cuda' else 0
        self.train_dataloader = DataLoader(
            DatasetSplit(dataset, idxs, poisoned_labels=poisoned_labels),
            batch_size=self.args.local_bs, shuffle=True, num_workers=num_workers)
        self.len_train = len(self.train_dataloader)

    def train(self, net):
        net.train()
        self.optimizer = Adam(net.parameters(), lr=self.args.lr)
        epoch_loss = []
        for _ in range(self.args.local_ep):
            batch_loss = []
            for ids, mask, target in self.train_dataloader:
                ids = ids.to(self.args.device)
                mask = mask.to(self.args.device)
                target = target.to(self.args.device)
                logits = net(ids, mask)
                loss = self.criterion(logits, target.long())
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                batch_loss.append(loss.item())
            epoch_loss.append(sum(batch_loss) / max(len(batch_loss), 1))
        state = {k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}
        del self.optimizer
        return state, sum(epoch_loss) / max(len(epoch_loss), 1)

