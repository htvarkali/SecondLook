"""Training and data preparation for the AG News regression benchmark."""
from collections import Counter
import csv
import hashlib
import io
from pathlib import Path
import re
import urllib.request

import numpy as np
import torch
from torch import nn

URL = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/train.csv"
SHA = "76a0a2d2f92b286371fe4d4044640910a04a803fdd2538e0f3f29a5c6f6b672e"
N, VOCAB, WIDTH, BATCH = 12288, 32768, 32, 128
TASKS = ("average", "segments")
GRID = list(range(64,185,8))
TOKEN = re.compile(r"[a-z0-9]+")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def dataset(path, development):
    if path is None:
        with urllib.request.urlopen(URL, timeout=90) as response:
            raw = response.read(31_000_000)
    else:
        raw = Path(path).read_bytes()
    if digest(raw) != SHA:
        raise ValueError("AG News training file checksum")
    used, texts, labels = set(), [], []
    rows = csv.reader(io.StringIO(raw.decode("utf-8")))
    count = 0
    for label, headline, body in rows:
        count += 1
        text = tuple(TOKEN.findall((headline+" "+body).lower())[:WIDTH])
        if not text or text in used:
            continue
        used.add(text)
        texts.append(text)
        labels.append(int(label)-1)
    if count!=120000 or set(labels)!=set(range(4)):
        raise ValueError("Unexpected corpus")
    ids = np.random.default_rng(412711).permutation(len(texts))
    train,dev,test = np.split(ids,[-2*N,-N])
    words = Counter(w for i in train for w in texts[i])
    ordered = sorted(words,key=lambda w:(-words[w],w))[:VOCAB-2]
    lookup = {w:j+2 for j,w in enumerate(ordered)}
    def encode(indices):
        x = np.zeros((len(indices),WIDTH),np.int32)
        for j,i in enumerate(indices):
            s = texts[i]
            x[j,:len(s)] = [lookup.get(w,1) for w in s]
        y = np.array(labels,dtype=np.int64)[indices]
        return torch.from_numpy(x),torch.from_numpy(y)
    return (encode(train),encode(dev if development else test),
            dict(cases=len(ids),train=len(train),permutation=digest(ids.astype("<i8").tobytes()),
                 vocabulary=digest("\n".join(ordered).encode())))


class TextModel(nn.Module):
    """Averaged embeddings or two positional pools with a residual block."""
    def __init__(self, task):
        super().__init__()
        self.parts = {"average":1,"segments":2}[task]
        d = 64 if self.parts==1 else 96
        self.tokens = nn.EmbeddingBag(VOCAB,d,mode="sum",sparse=True,padding_idx=0)
        nn.init.normal_(self.tokens.weight,0,.025)
        with torch.no_grad():
            self.tokens.weight[0].zero_()
        self.first = nn.Linear(d*self.parts,128)
        self.residual = nn.Linear(128,128) if self.parts==2 else None
        self.head = nn.Linear(128,4)

    def forward(self,x):
        pooled = self.tokens(x.reshape(-1,WIDTH//self.parts)).reshape(len(x),-1)
        h = self.first(pooled * ((WIDTH//self.parts)**-.5)).relu()
        if self.residual is not None:
            h = h + self.residual(h).relu()
        return self.head(h)


def prepare(task,seed,size,rate):
    torch.manual_seed(seed)
    net = TextModel(task)
    if rate<1:
        opt = torch.optim.Adagrad(net.parameters(),lr=rate,foreach=False)
    else:
        opt = torch.optim.SGD([{"params":net.tokens.parameters(),"lr":rate},
                               {"params":list(net.parameters())[1:]}], lr=.3,foreach=False)
    idx = np.random.default_rng(seed+421).permutation(size)[:GRID[-1]*BATCH]
    return net,opt,torch.from_numpy(idx.reshape(GRID[-1],BATCH))


def update(model,optimizer,train,batch):
    optimizer.zero_grad(set_to_none=True)
    x,y = train
    loss = nn.functional.cross_entropy(model(x.index_select(0,batch)),y.index_select(0,batch))
    loss.backward()
    optimizer.step()


@torch.inference_mode()
def read(net,layout,start,end):
    x,y = layout
    scores = net(x[start:end])
    if not torch.isfinite(scores).all():
        raise ArithmeticError("Nonfinite prediction")
    return scores.argmax(1).ne(y[start:end]).numpy(),scores.numpy()


def margins(scores,labels):
    copy = scores.copy()
    index = np.arange(len(scores)),labels.numpy()
    truth = copy[index]
    copy[index] = -np.inf
    return truth-copy.max(axis=1)
