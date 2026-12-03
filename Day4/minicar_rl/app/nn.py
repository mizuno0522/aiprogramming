# -*- coding: utf-8 -*-
"""numpy だけで書いた小さな MLP（tanh 隠れ層 2 つ）と Adam。

PyTorch を入れずに、模倣学習（回帰）と強化学習（PPO）の両方で同じネットワークを使うため。
重みは 7→32→32→2 で約 1,400 個。CPU で十分速い。
"""
import numpy as np


class MLP:
    def __init__(self, sizes=(7, 32, 32, 2), seed=0, out_scale=0.1):
        rng = np.random.default_rng(seed)
        self.W, self.b = [], []
        for i, (a, c) in enumerate(zip(sizes[:-1], sizes[1:])):
            s = np.sqrt(1.0 / a) * (out_scale if i == len(sizes) - 2 else 1.0)
            self.W.append(rng.normal(0, s, (a, c)))
            self.b.append(np.zeros(c))
        self.mu = np.zeros(sizes[0])      # 入力の標準化（学習データから決める）
        self.sd = np.ones(sizes[0])

    # ------------------------------------------------------------ 前向き・逆伝播
    def forward(self, X, keep=False):
        h = (X - self.mu) / self.sd
        cache = [h]
        n = len(self.W)
        for i in range(n):
            z = h @ self.W[i] + self.b[i]
            h = np.tanh(z) if i < n - 1 else z
            cache.append(h)
        return (h, cache) if keep else h

    __call__ = forward

    def backward(self, cache, dout):
        """dL/d出力 から各重みの勾配を返す（W, b の順に並べたリスト）。"""
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        d = dout
        for i in range(len(self.W) - 1, -1, -1):
            gW[i] = cache[i].T @ d
            gb[i] = d.sum(0)
            if i > 0:
                d = (d @ self.W[i].T) * (1 - cache[i] ** 2)
        return gW + gb

    def params(self):
        return self.W + self.b

    def n_params(self):
        return int(sum(p.size for p in self.params()))

    def copy(self):
        m = MLP.__new__(MLP)
        m.W = [w.copy() for w in self.W]
        m.b = [b.copy() for b in self.b]
        m.mu, m.sd = self.mu.copy(), self.sd.copy()
        return m

    def fit_scaler(self, X):
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-6

    def to_dict(self):
        return dict(W=[w.tolist() for w in self.W], b=[b.tolist() for b in self.b],
                    mu=self.mu.tolist(), sd=self.sd.tolist())


def from_dict(d):
    m = MLP.__new__(MLP)
    m.W = [np.array(w) for w in d["W"]]
    m.b = [np.array(b) for b in d["b"]]
    m.mu, m.sd = np.array(d["mu"]), np.array(d["sd"])
    return m


class Adam:
    def __init__(self, params, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, clip=0.5):
        self.p = params
        self.lr, self.b1, self.b2, self.eps, self.clip = lr, b1, b2, eps, clip
        self.m = [np.zeros_like(x) for x in params]
        self.v = [np.zeros_like(x) for x in params]
        self.t = 0

    def step(self, grads):
        if self.clip:
            norm = np.sqrt(sum(float((g ** 2).sum()) for g in grads))
            if norm > self.clip:
                grads = [g * (self.clip / norm) for g in grads]
        self.t += 1
        for p, g, m, v in zip(self.p, grads, self.m, self.v):
            m *= self.b1
            m += (1 - self.b1) * g
            v *= self.b2
            v += (1 - self.b2) * g * g
            mh = m / (1 - self.b1 ** self.t)
            vh = v / (1 - self.b2 ** self.t)
            p -= self.lr * mh / (np.sqrt(vh) + self.eps)


def fit_regression(net, X, Y, epochs=60, batch=256, lr=3e-3, seed=0, weights=None):
    """平均二乗誤差で回帰（模倣学習）。weights は出力ごとの重み。"""
    rng = np.random.default_rng(seed)
    opt = Adam(net.params(), lr=lr, clip=None)
    w = np.ones(Y.shape[1]) if weights is None else np.asarray(weights)
    for _ in range(epochs):
        idx = rng.permutation(len(X))
        for k in range(0, len(X), batch):
            j = idx[k:k + batch]
            out, cache = net.forward(X[j], keep=True)
            d = 2 * (out - Y[j]) * w / len(j)
            opt.step(net.backward(cache, d))
    return net
