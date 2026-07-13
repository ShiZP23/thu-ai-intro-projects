import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score
import numpy as np
import torch.nn.functional as F
from gensim.models import KeyedVectors
from sklearn.metrics import accuracy_score
import copy
import os

# ---------------- Data Utilities ----------------

# 数据加载函数
def load_data(path):
    texts, labels = [], []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            if '\t' not in line:
                continue
            label, text = line.strip().split('\t', 1)
            texts.append(text)
            labels.append(int(label))
    return texts, labels

# 数据集定义
class SentimentDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len=100):
        self.texts, self.labels = texts, labels
        self.vocab, self.max_len = vocab, max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        tokens = self.texts[idx].split()[:self.max_len]
        ids = [self.vocab.get(tok, self.vocab['<UNK>']) for tok in tokens]
        return torch.tensor(ids, dtype=torch.long), torch.tensor(self.labels[idx])

# 动态padding的collate函数
def collate_batch(batch):
    batch_ids, batch_labels = zip(*batch)
    lengths = [len(ids) for ids in batch_ids]
    max_len = max(lengths)
    padded = [torch.cat([ids, ids.new_full((max_len-len(ids),), 0)]) for ids in batch_ids]
    return torch.stack(padded), torch.stack(batch_labels)

# ---------------- MLP Model ----------------


class MLPClassifier(nn.Module):
    def __init__(self, embed_matrix, num_classes, hidden_dim=256, dropout=0.5):
        super().__init__()
        dim = embed_matrix.size(1)
        # 词嵌入层（预训练权重）
        self.embedding = nn.Embedding.from_pretrained(embed_matrix, freeze=False)
        # 全连接层初始化
        self.fc1 = nn.Linear(dim, hidden_dim)
        nn.init.kaiming_normal_(self.fc1.weight, mode='fan_in', nonlinearity='relu')
        self.fc2 = nn.Linear(hidden_dim, num_classes)
        nn.init.xavier_normal_(self.fc2.weight)  # 输出层使用Xavier初始化
        self.dropout = nn.Dropout(dropout) # Dropout层，防止过拟合
        
    def forward(self, x):
        x = self.embedding(x)  # (B, L, D)
        x = x.mean(dim=1)  # 池化：对每个batch的所有词的向量取均值，得到句子的表示
        x = F.relu(self.fc1(x))  # 激活函数ReLU
        x = self.dropout(x)
        return self.fc2(x)  # 输出分类结果

# ---------------- Training & Evaluation ----------------

def train_epoch(model, loader, opt, criterion, device):
    model.train()
    total_loss = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        opt.step()
        total_loss += loss.item()
    return total_loss / len(loader)

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    preds, trues = [], []
    for x, y in loader:
        x = x.to(device)
        out = model(x)
        preds += out.argmax(1).cpu().tolist()
        trues += y.tolist()
    acc = accuracy_score(trues, preds)
    return acc, f1_score(trues, preds, average='macro')

# ---------------- Main ----------------

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # load data
    train_txt, train_lbl = load_data('train.txt')
    val_txt, val_lbl = load_data('validation.txt')
    test_txt, test_lbl = load_data('test.txt')

    # 加载预训练词向量
    w2v = KeyedVectors.load_word2vec_format('wiki_word2vec_50.bin', binary=True)
    vocab = {'<PAD>': 0, '<UNK>': 1, **{w: i+2 for i, w in enumerate(w2v.index_to_key)}}
    embed = torch.FloatTensor(
        np.vstack(([np.zeros(w2v.vector_size)],
                   [np.random.randn(w2v.vector_size)],
                   [w2v[w] for w in w2v.index_to_key]))
    )

    # 数据加载器
    bs = 64
    tr_ds = SentimentDataset(train_txt, train_lbl, vocab)
    vl_ds = SentimentDataset(val_txt, val_lbl, vocab)
    te_ds = SentimentDataset(test_txt, test_lbl, vocab)
    tr_ld = DataLoader(tr_ds, batch_size=bs, shuffle=True, collate_fn=collate_batch)
    vl_ld = DataLoader(vl_ds, batch_size=bs, collate_fn=collate_batch)
    te_ld = DataLoader(te_ds, batch_size=bs, collate_fn=collate_batch)

    # MLP模型定义
    model = MLPClassifier(embed, num_classes=2).to(device)
    opt = optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()

    # 训练与评估
    best_f1, wait = 0, 0
    for epoch in range(20):
        loss = train_epoch(model, tr_ld, opt, crit, device)
        val_acc, val_f1 = evaluate(model, vl_ld, device)  # 解包返回值
        print(f"Epoch {epoch+1}: loss={loss:.4f}, val_acc={val_acc:.4f}, val_f1={val_f1:.4f}")
        if val_f1 > best_f1:
            best_f1, wait = val_f1, 0
            best_model = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= 3:
                print("Early stopping.")
                break
    model.load_state_dict(best_model)
    print("Test F1:", evaluate(model, te_ld, device))

if __name__ == '__main__':
    main()
