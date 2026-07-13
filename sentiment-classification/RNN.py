import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from gensim.models import KeyedVectors
from sklearn.metrics import f1_score
from sklearn.metrics import accuracy_score
import copy

# ---------------- Data Utilities ----------------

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

# dynamic padding collate function

def collate_batch(batch):
    batch_ids, batch_labels = zip(*batch)
    lengths = [len(ids) for ids in batch_ids]
    max_len = max(lengths)
    padded = [torch.cat([ids, ids.new_full((max_len-len(ids),), 0)]) for ids in batch_ids]
    return torch.stack(padded), torch.stack(batch_labels)

# ---------------- RNN Model ----------------

class RNNClassifier(nn.Module):
    def __init__(self, embed_matrix, hidden_size, num_classes, num_layers=1):
        super().__init__()
        num_embed, dim = embed_matrix.shape
        self.embedding = nn.Embedding.from_pretrained(embed_matrix, freeze=False)
        self.lstm = nn.LSTM(input_size=dim, hidden_size=hidden_size, num_layers=num_layers, 
                            batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_size * 2, num_classes)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.embedding(x)  # (B, L, D)
        _, (hidden, _) = self.lstm(x)  # hidden: (2, B, H)
        hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)  # (B, 2*H)
        return self.fc(self.dropout(hidden))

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
    # load
    train_txt, train_lbl = load_data('train.txt')
    val_txt, val_lbl = load_data('validation.txt')
    test_txt, test_lbl = load_data('test.txt')

    w2v = KeyedVectors.load_word2vec_format('wiki_word2vec_50.bin', binary=True)
    vocab = {'<PAD>':0, '<UNK>':1, **{w:i+2 for i,w in enumerate(w2v.index_to_key)}}
    embed = torch.FloatTensor(
        np.vstack(([np.zeros(w2v.vector_size)],
                   [np.random.randn(w2v.vector_size)],
                   [w2v[w] for w in w2v.index_to_key]))
    )

    # data loaders
    bs = 64
    tr_ds = SentimentDataset(train_txt, train_lbl, vocab)
    vl_ds = SentimentDataset(val_txt, val_lbl, vocab)
    te_ds = SentimentDataset(test_txt, test_lbl, vocab)
    tr_ld = DataLoader(tr_ds, batch_size=bs, shuffle=True, collate_fn=collate_batch)
    vl_ld = DataLoader(vl_ds, batch_size=bs, collate_fn=collate_batch)
    te_ld = DataLoader(te_ds, batch_size=bs, collate_fn=collate_batch)

    # Switch model here: CNNClassifier or RNNClassifier
    model = RNNClassifier(embed, hidden_size=100, num_classes=2, num_layers=2).to(device)
    opt = optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()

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