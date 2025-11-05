import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import numpy as np
import json
from collections import Counter
from tqdm import tqdm
import time
import os
import glob
import math
from transformers import get_linear_schedule_with_warmup


# --- 1. Configuration (Must match model_definitions.py) ---
class Config:
    # Model Dimensions
    d_model = 768
    n_heads = 12
    num_encoder_layers = 6
    num_decoder_layers = 6
    dim_feedforward = 3072

    # Data & Features
    IMG_FEATURE_DIM = 2048
    P = 100
    MAX_SEQ_LEN = 30

    # Training Parameters
    DROPUT_RATE = 0.1
    BATCH_SIZE = 256
    NUM_EPOCHS = 25
    LEARNING_RATE = 5e-5
    GRAD_CLIP_NORM = 1.0

    # Loss Scaling
    VQE_LOSS_WEIGHT = 0.5
    
    # Checkpoint Management
    CHECKPOINTS_TO_KEEP = 3 

    # Vocab
    MAX_VOCAB_SIZE = 15000
    PAD_TOKEN = '<pad>'
    UNK_TOKEN = '<unk>'
    START_TOKEN = '<start>'
    END_TOKEN = '<end>'
    VQA_TOKEN = '<vqa>'
    
    # Placeholder Indices (will be set after vocab is built/loaded)
    PAD_IDX = 0
    UNK_IDX = 1
    START_IDX = 2
    END_IDX = 3
    VQA_IDX = 4

config = Config()


# --- 2. File & Device Setup ---\
# NOTE: These paths are placeholders and should be updated based on your environment!
FEATURE_DIR_PATH = '/path/to/coco-bottom-up-features-adaptive-k/bottom-up-attention-features'
CHECKPOINT_DIR = 'vqa_e_sota_checkpoints'
VOCAB_FILE = 'static/vocab_mappings.json'

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# --- 3. Data Loading & Vocabulary ---
def build_vocab_and_mappings():
    print("Building vocabulary from combined data...")
    # NOTE: Update these paths to your dataset JSON files
    try:
        with open('/path/to/VQA-E_train_set.json', 'r') as f:
            train_data = json.load(f)
        with open('/path/to/VQA-E_val_set.json', 'r') as f:
            val_data = json.load(f)
    except FileNotFoundError:
        print("FATAL ERROR: VQA-E JSON files not found. Please update paths in train.py.")
        return None, None

    all_data = train_data + val_data
    all_tokens = []
    all_answers = []

    for item in all_data:
        all_tokens.extend(item['question'].lower().split())
        all_tokens.extend(item['explanation'][0].lower().split())
        all_answers.append(item['multiple_choice_answer'].lower())

    token_counts = Counter(all_tokens)
    sorted_tokens = [t for t, c in token_counts.most_common(config.MAX_VOCAB_SIZE - 4)]
    vocab = [config.PAD_TOKEN, config.UNK_TOKEN, config.START_TOKEN, config.END_TOKEN, config.VQA_TOKEN] + sorted_tokens
    word_to_idx = {word: idx for idx, word in enumerate(vocab)}
    idx_to_word = {idx: word for idx, word in enumerate(vocab)}

    answer_counts = Counter(all_answers)
    answer_vocab = sorted(answer_counts.keys())
    ans_to_idx = {ans: idx for idx, ans in enumerate(answer_vocab)}
    idx_to_ans = {idx: ans for idx, ans in enumerate(answer_vocab)}

    # Update global config with dynamic values
    global config
    config.VQE_VOCAB_SIZE = len(vocab)
    config.VQA_OUTPUT_SIZE = len(answer_vocab)
    config.PAD_IDX = word_to_idx[config.PAD_TOKEN]
    config.UNK_IDX = word_to_idx[config.UNK_TOKEN]
    config.START_IDX = word_to_idx[config.START_TOKEN]
    config.END_IDX = word_to_idx[config.END_TOKEN]
    config.VQA_IDX = word_to_idx[config.VQA_TOKEN]

    mappings = {
        'word_to_idx': word_to_idx,
        'idx_to_word': idx_to_word,
        'ans_to_idx': ans_to_idx,
        'idx_to_ans': idx_to_ans,
        'config': {k: getattr(config, k) for k in dir(config) if not k.startswith('_') and not k == 'VQA_TOKEN' and not k == 'PAD_TOKEN' and not k == 'UNK_TOKEN' and not k == 'START_TOKEN' and not k == 'END_TOKEN'}
    }

    # Save to static/ for inference use
    with open(VOCAB_FILE, 'w') as f:
        json.dump(mappings, f, indent=2)

    print(f"Vocab Size (V): {config.VQE_VOCAB_SIZE}")
    print(f"VQA Output Size (N): {config.VQA_OUTPUT_SIZE}")
    print(f"Vocabulary mappings saved to {VOCAB_FILE}")

    return all_data, mappings


def text_to_indices(text, w2i, max_len):
    """ Converts a sentence into token indices with START and END tags. """
    tokens = text.lower().split()[:max_len - 2]
    indices = [w2i[config.START_TOKEN]]
    for token in tokens:
        indices.append(w2i.get(token, w2i[config.UNK_TOKEN]))
    indices.append(w2i[config.END_TOKEN])
    return torch.tensor(indices, dtype=torch.long)


class VQAEDataset(Dataset):
    """ Custom Dataset for VQA-E, handles feature loading and padding mask creation. """
    def __init__(self, data, w2i, a2i, feature_dir_path):
        self.data = data
        self.w2i = w2i
        self.a2i = a2i
        self.feature_dir_path = feature_dir_path

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        img_id = item['img_id']

        feature_file_path = os.path.join(self.feature_dir_path, f"{img_id}.npy")
        try:
            # Load features (adaptive K)
            img_features = np.load(feature_file_path).squeeze().astype(np.float32)
            if img_features.shape[0] > config.P:
                img_features = img_features[:config.P, :]
        except Exception:
            # Fallback for missing/corrupt files
            img_features = np.random.randn(1, config.IMG_FEATURE_DIM).astype(np.float32)

        Q_indices = text_to_indices(item['question'], self.w2i, config.MAX_SEQ_LEN)
        E_indices = text_to_indices(item['explanation'][0], self.w2i, config.MAX_SEQ_LEN)

        vqa_answer = item['multiple_choice_answer'].lower()
        vqa_target_idx = self.a2i.get(vqa_answer, -1)

        return {
            'img_features': torch.tensor(img_features),
            'Q_indices': Q_indices,
            'E_indices': E_indices,
            'vqa_target_idx': torch.tensor(vqa_target_idx, dtype=torch.long)
        }


def collate_fn(batch):
    """ Pads sequences and generates masks for the batch. """
    filtered_batch = [item for item in batch if item['vqa_target_idx'] != -1]
    if not filtered_batch:
        return None

    img_features = [item['img_features'] for item in filtered_batch]
    Q_indices = [item['Q_indices'] for item in filtered_batch]
    E_indices = [item['E_indices'] for item in filtered_batch]
    vqa_target_idxs = [item['vqa_target_idx'] for item in filtered_batch]

    Q_indices_padded = pad_sequence(Q_indices, batch_first=True, padding_value=config.PAD_IDX)
    E_indices_padded = pad_sequence(E_indices, batch_first=True, padding_value=config.PAD_IDX)
    
    img_features_padded = pad_sequence(img_features, batch_first=True, padding_value=0.0)

    img_lengths = [f.shape[0] for f in img_features]
    B = len(img_lengths)
    K_max = img_features_padded.shape[1]

    img_pad_mask = torch.arange(K_max).expand(B, K_max) >= torch.tensor(img_lengths).unsqueeze(1)

    Q_pad_mask = (Q_indices_padded == config.PAD_IDX)
    E_pad_mask = (E_indices_padded == config.PAD_IDX)
    
    vqa_targets_stacked = torch.stack(vqa_target_idxs)

    return {
        'img_features': img_features_padded, 
        'img_pad_mask': img_pad_mask, 
        'Q_indices': Q_indices_padded,
        'Q_pad_mask': Q_pad_mask,
        'E_indices': E_indices_padded,
        'E_pad_mask': E_pad_mask,
        'vqa_target_idx': vqa_targets_stacked
    }


# --- 4. SOTA Model Architecture (Moved here from model_definitions.py for self-contained training) ---

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.size(0)]
        return self.dropout(x)


class SOTA_VQA_E_Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        d_model = config.d_model

        self.img_encoder = nn.Linear(config.IMG_FEATURE_DIM, d_model)
        self.img_pos_embed = nn.Embedding(config.P, d_model)
        self.q_embed = nn.Embedding(config.VQE_VOCAB_SIZE, d_model, padding_idx=config.PAD_IDX) 
        self.vqa_token = nn.Parameter(torch.randn(1, 1, d_model))
        
        # Use standard Transformer Positional Encoding for text sequence
        self.q_pos_embed = PositionalEncoding(d_model, config.DROPUT_RATE, config.MAX_SEQ_LEN)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=config.n_heads, dim_feedforward=config.dim_feedforward,
            dropout=config.DROPUT_RATE, batch_first=True
        )
        self.multimodal_encoder = nn.TransformerEncoder(encoder_layer, num_layers=config.num_encoder_layers)

        self.vqa_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, config.VQA_OUTPUT_SIZE) 
        )
        
        self.vqe_embed = nn.Embedding(config.VQE_VOCAB_SIZE, d_model, padding_idx=config.PAD_IDX)
        self.vqe_pos_embed = PositionalEncoding(d_model, config.DROPUT_RATE, config.MAX_SEQ_LEN)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=config.n_heads, dim_feedforward=config.dim_feedforward,
            dropout=config.DROPUT_RATE, batch_first=True
        )
        self.vqe_decoder = nn.TransformerDecoder(decoder_layer, num_layers=config.num_decoder_layers)
        self.vqe_fc_decode = nn.Linear(d_model, config.VQE_VOCAB_SIZE)
        
        self.vqe_fc_decode.weight = self.vqe_embed.weight # Weight tying

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def generate_square_subsequent_mask(self, sz):
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask
    
    def forward(self, img_features, Q_indices, Q_pad_mask, E_indices, E_pad_mask, img_pad_mask):
        B, K_max, _ = img_features.shape
        
        vqa_token = self.vqa_token.expand(B, -1, -1)
        
        img_feats = self.img_encoder(img_features)
        pos = torch.arange(0, K_max, device=img_features.device).unsqueeze(0).expand(B, -1)
        img_feats = img_feats + self.img_pos_embed(pos)

        q_feats = self.q_embed(Q_indices)
        q_feats = self.q_pos_embed(q_feats.transpose(0, 1)).transpose(0, 1)

        src = torch.cat([vqa_token, img_feats, q_feats], dim=1)
        vqa_mask = torch.zeros(B, 1, dtype=torch.bool, device=img_features.device)
        src_pad_mask = torch.cat([vqa_mask, img_pad_mask, Q_pad_mask], dim=1)

        memory = self.multimodal_encoder(src, src_key_padding_mask=src_pad_mask)

        # VQA Prediction
        vqa_pooled_output = memory[:, 0]
        vqa_logits = self.vqa_head(vqa_pooled_output)

        # VQE Prediction (Training)
        E_indices_input = E_indices[:, :-1]
        E_pad_mask_input = E_pad_mask[:, :-1]

        tgt_seq_len = E_indices_input.size(1)
        tgt_mask = self.generate_square_subsequent_mask(tgt_seq_len).to(img_features.device)

        vqe_feats = self.vqe_embed(E_indices_input)
        vqe_feats = self.vqe_pos_embed(vqe_feats.transpose(0, 1)).transpose(0, 1)

        vqe_output = self.vqe_decoder(
            tgt=vqe_feats,
            memory=memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=E_pad_mask_input,
            memory_key_padding_mask=src_pad_mask
        )

        vqe_logits = self.vqe_fc_decode(vqe_output)

        return vqa_logits, vqe_logits


# --- 5. Loss & Training Loop Helpers ---

def multi_task_loss(vqa_logits, vqe_logits, vqa_target_idx, E_ground_truth, pad_idx):
    # L_vqa: Multi-Class Cross-Entropy
    L_vqa = F.cross_entropy(vqa_logits, vqa_target_idx, reduction='sum')

    # L_vqe: Cross-Entropy for sequence
    target = E_ground_truth[:, 1:] 

    L_vqe = F.cross_entropy(vqe_logits.reshape(-1, vqe_logits.size(-1)),
                            target.reshape(-1),
                            ignore_index=pad_idx,
                            reduction='sum')

    # Weighted total loss
    L_total = L_vqa + (L_vqe * config.VQE_LOSS_WEIGHT)

    return L_total, L_vqa, L_vqe

def prune_checkpoints(checkpoint_dir, checkpoints_to_keep):
    """ Deletes old checkpoints, keeping the N most recent and milestones. """
    milestone_epochs = {5, 10, 15, 20, 25}
    all_checkpoints = glob.glob(os.path.join(checkpoint_dir, 'sota_vqa_e_epoch_*.pth'))
    all_checkpoints.sort(key=os.path.getmtime)

    checkpoints_to_keep_set = set()
    checkpoints_to_keep_set.update(all_checkpoints[-checkpoints_to_keep:])
    
    for ckpt_file in all_checkpoints:
        try:
            basename = os.path.basename(ckpt_file)
            epoch_num = int(basename.split('_')[-1].split('.')[0])
            if epoch_num in milestone_epochs:
                checkpoints_to_keep_set.add(ckpt_file)
        except Exception:
            continue
    
    checkpoints_to_delete = [
        ckpt_file for ckpt_file in all_checkpoints 
        if ckpt_file not in checkpoints_to_keep_set
    ]
    
    if checkpoints_to_delete:
        for ckpt_file in checkpoints_to_delete:
            try:
                os.remove(ckpt_file)
                print(f"  Removed: {os.path.basename(ckpt_file)}")
            except OSError as e:
                print(f"  Error removing {os.path.basename(ckpt_file)}: {e}")
    else:
        print("  No old checkpoints to remove.")


def main_train():
    global config
    
    # --- 1. Load Data & Build Vocab ---
    data_and_mappings = build_vocab_and_mappings()
    if data_and_mappings is None:
        return
    all_data, mappings = data_and_mappings

    # --- 2. Create Dataloader ---
    try:
        combined_dataset = VQAEDataset(all_data, mappings['word_to_idx'], mappings['ans_to_idx'], FEATURE_DIR_PATH)
        num_workers = min(os.cpu_count(), 8)
        train_loader = DataLoader(
            combined_dataset,
            batch_size=config.BATCH_SIZE,
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=num_workers,
            pin_memory=True
        )
        print(f"Combined Train Dataloader ready with {len(train_loader)} batches per epoch.")
    except Exception as e:
        print(f"\n---!!! DATALOADER FAILED !!!---")
        print(f"Error: {e}. Check FEATURE_DIR_PATH and dataset files.")
        return

    # --- 3. Initialize Model & Training Tools ---
    model = SOTA_VQA_E_Model(config)

    if torch.cuda.device_count() > 1:
        print(f"Let's use {torch.cuda.device_count()} GPUs!")
        model = nn.DataParallel(model)
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE)

    num_training_steps = len(train_loader) * config.NUM_EPOCHS
    num_warmup_steps = int(num_training_steps * 0.1)

    print(f"Total steps: {num_training_steps}, Warmup steps: {num_warmup_steps}")

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps
    )
    
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    # --- 4. Checkpoint Loading Logic ---
    start_epoch = 0
    all_checkpoints = glob.glob(os.path.join(CHECKPOINT_DIR, 'sota_vqa_e_epoch_*.pth'))

    if all_checkpoints:
        all_checkpoints.sort(key=os.path.getmtime)
        latest_checkpoint_path = all_checkpoints[-1]
        print(f"--- Attempting to resume from checkpoint: {latest_checkpoint_path} ---")

        model_to_load = model.module if isinstance(model, nn.DataParallel) else model
        
        try:
            checkpoint = torch.load(latest_checkpoint_path, map_location=device)
            
            model_to_load.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            scaler.load_state_dict(checkpoint['scaler_state_dict'])
            start_epoch = checkpoint['epoch']
            print(f"--- Successfully loaded checkpoint from epoch {start_epoch}. Resuming training. ---")

        except Exception as e:
            print(f"Error loading checkpoint: {e}. Starting from scratch.")
            start_epoch = 0
    else:
        print("--- No checkpoint found. Starting training from scratch. ---")

    # --- 5. Main Training Loop ---
    print(f"--- Starting VQA-E Training (Total {config.NUM_EPOCHS} Epochs) ---")

    for epoch in range(start_epoch, config.NUM_EPOCHS):
        model.train()
        total_loss = 0
        total_vqa_loss = 0
        total_vqe_loss = 0
        total_samples = 0
        start_time = time.time()

        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{config.NUM_EPOCHS}", unit="batch")

        for batch in progress_bar:
            if batch is None:
                continue

            current_batch_size = batch['img_features'].size(0)

            img_features = batch['img_features'].to(device, non_blocking=True)
            img_pad_mask = batch['img_pad_mask'].to(device, non_blocking=True)
            Q_indices = batch['Q_indices'].to(device, non_blocking=True)
            Q_pad_mask = batch['Q_pad_mask'].to(device, non_blocking=True)
            E_indices = batch['E_indices'].to(device, non_blocking=True)
            E_pad_mask = batch['E_pad_mask'].to(device, non_blocking=True)
            vqa_target_idx = batch['vqa_target_idx'].to(device, non_blocking=True)

            optimizer.zero_grad()

            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                vqa_logits, vqe_logits = model(
                    img_features, Q_indices, Q_pad_mask, E_indices, E_pad_mask, img_pad_mask
                )

                L_total_batch, L_vqa_batch, L_vqe_batch = multi_task_loss(
                    vqa_logits, vqe_logits, vqa_target_idx, E_indices, config.PAD_IDX
                )

            scaler.scale(L_total_batch).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP_NORM)

            scaler.step(optimizer)
            scaler.update()

            scheduler.step()

            # Accumulate metrics
            total_loss += L_total_batch.item()
            total_vqa_loss += L_vqa_batch.item()
            total_vqe_loss += (L_vqe_batch.item() * config.VQE_LOSS_WEIGHT)
            total_samples += current_batch_size

            # Live loss update
            if (total_samples > 0):
                avg_loss = total_loss / total_samples
                avg_vqa = total_vqa_loss / total_samples
                avg_vqe = total_vqe_loss / total_samples

                progress_bar.set_postfix(
                    avg_loss=f"{avg_loss:.4f}",
                    vqa=f"{avg_vqa:.4f}",
                    vqe=f"{avg_vqe:.4f}",
                    lr=f"{scheduler.get_last_lr()[0]:.1e}"
                )

        # --- End of Epoch Saving and Pruning ---
        end_time = time.time()
        epoch_duration = end_time - start_time

        avg_loss = total_loss / total_samples
        avg_vqa = total_vqa_loss / total_samples
        avg_vqe = total_vqe_loss / total_samples

        print(f"\nEpoch {epoch + 1} Finished in {epoch_duration:.2f}s.")
        print(f"  Avg Total Loss (per sample): {avg_loss:.4f}")
        print(f"  Avg VQA Loss (per sample):   {avg_vqa:.4f}")
        print(f"  Avg VQE Loss (per sample):   {avg_vqe:.4f}")

        current_epoch_num = epoch + 1
        checkpoint_path = os.path.join(CHECKPOINT_DIR, f'sota_vqa_e_epoch_{current_epoch_num}.pth')
        
        model_state = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()

        torch.save({
            'epoch': current_epoch_num,
            'model_state_dict': model_state,
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'scaler_state_dict': scaler.state_dict(),
        }, checkpoint_path)
        
        print(f"Saved checkpoint: {checkpoint_path}")

        prune_checkpoints(CHECKPOINT_DIR, config.CHECKPOINTS_TO_KEEP)

    print("\n--- SOTA Backbone Model Training Complete ---")


if __name__ == "__main__":
    main_train()