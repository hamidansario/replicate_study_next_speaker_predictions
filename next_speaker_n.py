import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import ast
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import accuracy_score, f1_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================================================
# 1. LOAD + SPLIT
# =========================================================

df = pd.read_csv("Btr002_event_correct_overlap_fixed.csv")

if not df["start_time"].is_monotonic_increasing:
    df = df.sort_values("start_time").reset_index(drop=True)

N = len(df)
train_end = int(0.70 * N)
val_end   = int(0.85 * N)

train_df = df.iloc[:train_end].reset_index(drop=True)
val_df   = df.iloc[train_end:val_end].reset_index(drop=True)
test_df  = df.iloc[val_end:].reset_index(drop=True)

print("Train:", len(train_df), "Val:", len(val_df), "Test:", len(test_df))

# =========================================================
# 2. SPEAKER INDEXING
# =========================================================

speakers = df["speaker"].unique().tolist()
speaker2id = {spk: i for i, spk in enumerate(speakers)}
num_speakers = len(speakers)

for split in [train_df, val_df, test_df]:
    split["speaker_id"] = split["speaker"].map(speaker2id)
    split["next_speaker_id"] = split["next_speaker"].map(speaker2id)

print("Speakers:", num_speakers)

# =========================================================
# 3. SEGMENTATION
# =========================================================

def create_segments(df, segment_size=128, overlap=32):
    segments = []
    step = segment_size - overlap
    for start in range(0, len(df), step):
        end = start + segment_size
        if end > len(df):
            break
        segments.append(df.iloc[start:end].reset_index(drop=True))
    return segments

train_segments = create_segments(train_df)
val_segments   = create_segments(val_df)
test_segments  = create_segments(test_df)

print("Train segments:", len(train_segments))

# =========================================================
# 4. GRAPH BUILDER
# =========================================================

def build_edges_segment(segment_df, P=30, F=10):
    edge_index = []
    edge_type = []

    N = len(segment_df)

    for i in range(N):

        # Self loop
        edge_index.append([i, i])
        edge_type.append(4)

        # Temporal edges
        for j in range(max(0, i-P), min(N, i+F)):
            if i == j:
                continue

            same = segment_df.loc[i, "speaker_id"] == segment_df.loc[j, "speaker_id"]

            if j < i:
                rel = 0 if same else 1
            else:
                rel = 2 if same else 3

            edge_index.append([j, i])
            edge_type.append(rel)

        # Overlap edges
        overlap_value = segment_df.loc[i, "overlap_speakers"]

        if pd.notna(overlap_value) and overlap_value not in ["", "[]"]:
            try:
                overlap_list = ast.literal_eval(overlap_value)
            except:
                overlap_list = []

            for spk in overlap_list:
                if spk in speaker2id:
                    candidates = segment_df[
                        (segment_df["speaker"] == spk) &
                        (segment_df.index < i)
                    ].index

                    if len(candidates) > 0:
                        j = candidates[-1]
                        edge_index.append([j, i])
                        edge_type.append(5)

    edge_index = torch.tensor(edge_index).t().long()
    edge_type = torch.tensor(edge_type).long()

    return edge_index, edge_type

# =========================================================
# 5. MODEL COMPONENTS
# =========================================================

class TextEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = AutoModel.from_pretrained("roberta-base")
        for param in self.model.parameters():
            param.requires_grad = False  # Freeze encoder

    def forward(self, input_ids, attention_mask):
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids,
                                 attention_mask=attention_mask)
        return outputs.last_hidden_state[:, 0, :]

class SpeakerMemory(nn.Module):
    def __init__(self, hidden_dim, num_speakers):
        super().__init__()
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.hidden_dim = hidden_dim
        self.num_speakers = num_speakers

    def forward(self, x, speaker_ids):
        memory = [torch.zeros(self.hidden_dim, device=x.device)
                  for _ in range(self.num_speakers)]
        updated = []

        for i in range(x.size(0)):
            spk = speaker_ids[i].item()
            mem_prev = memory[spk]
            mem_new = self.gru(x[i], mem_prev)
            memory[spk] = mem_new
            updated.append(x[i] + mem_new)

        return torch.stack(updated)

class RelationalGraphLayer(nn.Module):
    def __init__(self, dim, num_relations):
        super().__init__()
        self.relations = nn.ModuleList(
            [nn.Linear(dim, dim) for _ in range(num_relations)]
        )
        self.self_loop = nn.Linear(dim, dim)

    def forward(self, x, edge_index, edge_type):
        out = self.self_loop(x)
        for r in range(len(self.relations)):
            mask = (edge_type == r)
            if mask.sum() == 0:
                continue
            edges = edge_index[:, mask]
            src, dst = edges
            out[dst] += self.relations[r](x[src])
        return out

class GraphTransformer(nn.Module):
    def __init__(self, dim, heads=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim)
        )
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x):
        attn_out, _ = self.attn(x, x, x)
        x = self.norm1(x + attn_out)
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)
        return x

class HMRTGN(nn.Module):
    def __init__(self, hidden_dim, num_relations, num_speakers):
        super().__init__()
        self.text_encoder = TextEncoder()
        self.speaker_memory = SpeakerMemory(hidden_dim, num_speakers)
        self.rgcn = RelationalGraphLayer(hidden_dim, num_relations)
        self.graph_transformer = GraphTransformer(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_speakers)

    def forward(self, input_ids, attention_mask,
                speaker_ids, edge_index, edge_type):

        x = self.text_encoder(input_ids, attention_mask)
        x = self.speaker_memory(x, speaker_ids)
        x = self.rgcn(x, edge_index, edge_type)
        x = self.graph_transformer(x)
        return self.classifier(x)

# =========================================================
# 6. TRAINING SETUP
# =========================================================

tokenizer = AutoTokenizer.from_pretrained("roberta-base")

model = HMRTGN(
    hidden_dim=768,
    num_relations=6,
    num_speakers=num_speakers
).to(device)

# ---- Class weights ----
counts = train_df["next_speaker_id"].value_counts().sort_index()
weights = 1.0 / torch.tensor(counts.values, dtype=torch.float)
weights = weights / weights.sum() * len(weights)
weights = weights.to(device)

criterion = nn.CrossEntropyLoss(weight=weights)

optimizer = optim.Adam(model.parameters(), lr=1e-4)

# =========================================================
# 7. EVALUATION FUNCTION
# =========================================================

def evaluate(segments):
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for seg in segments:
            edge_index, edge_type = build_edges_segment(seg)
            edge_index = edge_index.to(device)
            edge_type = edge_type.to(device)

            inputs = tokenizer(
                seg["utterance_flow"].tolist(),
                padding=True,
                truncation=True,
                return_tensors="pt",
                max_length=128
            ).to(device)

            speaker_ids = torch.tensor(
                seg["speaker_id"].values
            ).to(device)

            logits = model(
                inputs["input_ids"],
                inputs["attention_mask"],
                speaker_ids,
                edge_index,
                edge_type
            )

            preds = torch.argmax(logits[:-1], dim=1).cpu().numpy()
            labels = speaker_ids[1:].cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(labels)

    return accuracy_score(all_labels, all_preds), \
           f1_score(all_labels, all_preds, average="macro")

# =========================================================
# 8. TRAIN LOOP
# =========================================================

epochs = 5

for epoch in range(epochs):
    model.train()

    for seg in train_segments:
        optimizer.zero_grad()

        edge_index, edge_type = build_edges_segment(seg)
        edge_index = edge_index.to(device)
        edge_type = edge_type.to(device)

        inputs = tokenizer(
            seg["utterance_flow"].tolist(),
            padding=True,
            truncation=True,
            return_tensors="pt",
            max_length=128
        ).to(device)

        speaker_ids = torch.tensor(
            seg["speaker_id"].values
        ).to(device)

        logits = model(
            inputs["input_ids"],
            inputs["attention_mask"],
            speaker_ids,
            edge_index,
            edge_type
        )

        loss = criterion(logits[:-1], speaker_ids[1:])
        loss.backward()
        optimizer.step()

    val_acc, val_f1 = evaluate(val_segments)
    print(f"Epoch {epoch+1} | Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f}")

print("Training complete.")