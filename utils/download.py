#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Download paper datasets/models into the repo when they are missing.

Paper lineup used here:
  MNIST + CNN, CIFAR-10 + ResNet18, Adult + MLP, AG News + BERT
  (AG News replaces THUCNews, which is no longer reliably downloadable.)
"""
import os
import urllib.request

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

DATA_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))
PRETRAINED_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'pretrained'))

ADULT_COLS = [
    'age', 'workclass', 'fnlwgt', 'education', 'education-num', 'marital-status',
    'occupation', 'relationship', 'race', 'sex', 'capital-gain', 'capital-loss',
    'hours-per-week', 'native-country', 'income',
]
ADULT_NUM = ['age', 'education-num', 'capital-gain', 'capital-loss', 'hours-per-week']
ADULT_CAT = [
    'workclass', 'education', 'marital-status', 'occupation',
    'relationship', 'race', 'sex', 'native-country',
]
UCI_ADULT_DATA = 'https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data'
UCI_ADULT_TEST = 'https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.test'
AG_NEWS_TRAIN = 'https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/train.csv'
AG_NEWS_TEST = 'https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/test.csv'


def _download(url, dest):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.isfile(dest) and os.path.getsize(dest) > 0:
        return dest
    print('Downloading {} -> {}'.format(url, dest))
    tmp = dest + '.part'
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, dest)
    return dest


def _read_adult_csv(path, skip_first_junk=False):
    df = pd.read_csv(
        path, header=None, names=ADULT_COLS, skipinitialspace=True,
        na_values=['?'], skiprows=1 if skip_first_junk else 0)
    df = df.dropna(how='all')
    df = df[df['age'].notna()]
    for c in ADULT_CAT + ['income']:
        df[c] = df[c].astype(str).str.strip().str.replace(r'\.$', '', regex=True)
        df[c] = df[c].replace({'nan': 'Missing', '?': 'Missing'})
    df[ADULT_NUM] = df[ADULT_NUM].apply(pd.to_numeric, errors='coerce')
    df = df.dropna(subset=ADULT_NUM)
    df['y'] = (df['income'].str.contains('>50K')).astype(np.float32)
    return df


def ensure_adult():
    """Return (train_npz, test_npz). Builds  one-hot tabular features locally."""
    out_dir = os.path.join(DATA_ROOT, 'adult')
    train_npz = os.path.join(out_dir, 'adult.train.npz')
    test_npz = os.path.join(out_dir, 'adult.test.npz')
    if os.path.isfile(train_npz) and os.path.isfile(test_npz):
        return train_npz, test_npz

    raw_train = _download(UCI_ADULT_DATA, os.path.join(out_dir, 'adult.data'))
    raw_test = _download(UCI_ADULT_TEST, os.path.join(out_dir, 'adult.test'))
    df_tr = _read_adult_csv(raw_train, skip_first_junk=False)
    df_te = _read_adult_csv(raw_test, skip_first_junk=True)

    cat_tr = pd.get_dummies(df_tr[ADULT_CAT], dummy_na=False)
    cat_te = pd.get_dummies(df_te[ADULT_CAT], dummy_na=False)
    cat_tr, cat_te = cat_tr.align(cat_te, join='outer', axis=1, fill_value=0)

    def pack(df, cat):
        num = df[ADULT_NUM].astype(np.float32).values
        x = np.concatenate([num, cat.astype(np.float32).values], axis=1)
        y = df['y'].values.reshape(-1, 1)
        return np.concatenate([x, y], axis=1).astype(np.float32)

    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(train_npz, arr_0=pack(df_tr, cat_tr))
    np.savez_compressed(test_npz, arr_0=pack(df_te, cat_te))
    print('Adult features: train {} test {}'.format(
        np.load(train_npz)['arr_0'].shape, np.load(test_npz)['arr_0'].shape))
    return train_npz, test_npz


def ensure_ag_news():
    """Download AG News CSV (THUCNews replacement). Returns (train_csv, test_csv)."""
    out_dir = os.path.join(DATA_ROOT, 'ag_news')
    train_csv = os.path.join(out_dir, 'train.csv')
    test_csv = os.path.join(out_dir, 'test.csv')
    _download(AG_NEWS_TRAIN, train_csv)
    _download(AG_NEWS_TEST, test_csv)
    return train_csv, test_csv


def load_ag_news_frames():
    train_csv, test_csv = ensure_ag_news()

    def read(path):
        df = pd.read_csv(path, header=None, names=['Labels', 'Title', 'Description'])
        df['Body'] = (df['Title'].fillna('') + ' ' + df['Description'].fillna('')).str.strip()
        # original labels are 1..4
        df['Labels'] = df['Labels'].astype(int) - 1
        return df[['Body', 'Labels']]

    return read(train_csv), read(test_csv)


# Direct file URLs (ModelScope). huggingface.co / hf-mirror often 308 to a blocked host.
BERT_FILE_URLS = {
    'config.json': 'https://www.modelscope.cn/models/google-bert/bert-base-uncased/resolve/master/config.json',
    'vocab.txt': 'https://www.modelscope.cn/models/google-bert/bert-base-uncased/resolve/master/vocab.txt',
    'tokenizer_config.json': 'https://www.modelscope.cn/models/google-bert/bert-base-uncased/resolve/master/tokenizer_config.json',
    'tokenizer.json': 'https://www.modelscope.cn/models/google-bert/bert-base-uncased/resolve/master/tokenizer.json',
    'pytorch_model.bin': 'https://www.modelscope.cn/models/google-bert/bert-base-uncased/resolve/master/pytorch_model.bin',
}


def ensure_bert(save_dir=None):
    """Download bert-base-uncased weights into ./pretrained if missing."""
    save_dir = save_dir or os.path.join(PRETRAINED_ROOT, 'bert-base-uncased')
    os.makedirs(save_dir, exist_ok=True)
    weight = os.path.join(save_dir, 'pytorch_model.bin')
    cfg = os.path.join(save_dir, 'config.json')
    vocab = os.path.join(save_dir, 'vocab.txt')
    if os.path.isfile(weight) and os.path.getsize(weight) > 100000000 and os.path.isfile(cfg) and os.path.isfile(vocab):
        return save_dir
    print('Downloading bert-base-uncased files -> {}'.format(save_dir))
    for name, url in BERT_FILE_URLS.items():
        dest = os.path.join(save_dir, name)
        if os.path.isfile(dest) and os.path.getsize(dest) > 0:
            continue
        _download(url, dest)
    return save_dir


def load_bert_backbone(save_dir=None):
    """Load local bert-base-uncased. Eager attn: MPS SDPA rejects dropout."""
    from transformers import BertModel
    path = ensure_bert(save_dir)
    try:
        model = BertModel.from_pretrained(path, attn_implementation='eager')
    except TypeError:
        model = BertModel.from_pretrained(path)
    if hasattr(model.config, 'attention_probs_dropout_prob'):
        model.config.attention_probs_dropout_prob = 0.0
    return model


class TokenizedTextDataset(Dataset):
    def __init__(self, df, tokenizer, max_length=128):
        texts = df['Body'].astype(str).tolist()
        self.targets = torch.tensor(df['Labels'].tolist(), dtype=torch.long)
        enc = tokenizer(
            texts, padding='max_length', truncation=True,
            max_length=max_length, return_tensors='pt')
        self.input_ids = enc['input_ids']
        self.attention_mask = enc['attention_mask']

    def __len__(self):
        return int(self.targets.shape[0])

    def __getitem__(self, index):
        return self.input_ids[index], self.attention_mask[index], self.targets[index]
