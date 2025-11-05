import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# --- 1. Configuration Class (Copied from inference.py) ---
# This MUST match the configuration used during training to load weights correctly.
class Config:
    d_model = 768
    n_heads = 12
    num_encoder_layers = 6
    num_decoder_layers = 6
    dim_feedforward = 3072
    IMG_FEATURE_DIM = 2048
    P = 100
    MAX_SEQ_LEN = 30
    DROPUT_RATE = 0.1
    BATCH_SIZE = 256
    NUM_EPOCHS = 25
    LEARNING_RATE = 5e-5
    GRAD_CLIP_NORM = 1.0
    VQE_LOSS_WEIGHT = 0.5
    MAX_VOCAB_SIZE = 15000
    PAD_TOKEN = '<pad>'
    UNK_TOKEN = '<unk>'
    START_TOKEN = '<start>'
    END_TOKEN = '<end>'
    VQA_TOKEN = '<vqa>'
    
    # These will be dynamically populated from vocab_mappings.json
    PAD_IDX = 0
    UNK_IDX = 1
    START_IDX = 2
    END_IDX = 3
    VQA_IDX = 4
    VQE_VOCAB_SIZE = MAX_VOCAB_SIZE + 1 # Default, will be overwritten
    VQA_OUTPUT_SIZE = 1000 # Default, will be overwritten


# --- 2. Model Architecture Definitions (Copied from inference.py) ---

class PositionalEncoding(nn.Module):
    """ Standard Sinusoidal Positional Encoding """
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
        """
        Initialize the model with a Config object.
        """
        super().__init__()
        self.config = config
        d_model = config.d_model

        self.img_encoder = nn.Linear(config.IMG_FEATURE_DIM, d_model)
        self.img_pos_embed = nn.Embedding(config.P, d_model)
        
        # Uses dynamically loaded PAD_IDX and VQE_VOCAB_SIZE
        self.q_embed = nn.Embedding(config.VQE_VOCAB_SIZE, d_model, padding_idx=config.PAD_IDX) 
        self.q_pos_embed = PositionalEncoding(d_model, config.DROPUT_RATE, config.MAX_SEQ_LEN)
        self.vqa_token = nn.Parameter(torch.randn(1, 1, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=config.n_heads, dim_feedforward=config.dim_feedforward,
            dropout=config.DROPUT_RATE, batch_first=True
        )
        self.multimodal_encoder = nn.TransformerEncoder(encoder_layer, num_layers=config.num_encoder_layers)

        self.vqa_head = nn.Sequential(
            nn.LayerNorm(d_model),
            # Uses dynamically loaded VQA_OUTPUT_SIZE
            nn.Linear(d_model, config.VQA_OUTPUT_SIZE) 
        )
        
        # Uses dynamically loaded PAD_IDX and VQE_VOCAB_SIZE
        self.vqe_embed = nn.Embedding(config.VQE_VOCAB_SIZE, d_model, padding_idx=config.PAD_IDX)
        self.vqe_pos_embed = PositionalEncoding(d_model, config.DROPUT_RATE, config.MAX_SEQ_LEN)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=config.n_heads, dim_feedforward=config.dim_feedforward,
            dropout=config.DROPUT_RATE, batch_first=True
        )
        self.vqe_decoder = nn.TransformerDecoder(decoder_layer, num_layers=config.num_decoder_layers)
        self.vqe_fc_decode = nn.Linear(d_model, config.VQE_VOCAB_SIZE)
        
        # Weight tying
        if hasattr(self.vqe_embed, 'weight'):
            self.vqe_fc_decode.weight = self.vqe_embed.weight

    def generate_square_subsequent_mask(self, sz):
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask

    def get_encoder_memory(self, img_features, Q_indices, Q_pad_mask, img_pad_mask, device):
        """ Runs the encoder part of the model to get the memory. """
        B, K_max, _ = img_features.shape
        vqa_token = self.vqa_token.expand(B, -1, -1)
        
        img_feats = self.img_encoder(img_features)
        pos = torch.arange(0, K_max, device=device).unsqueeze(0).expand(B, -1)
        img_feats = img_feats + self.img_pos_embed(pos)

        q_feats = self.q_embed(Q_indices)
        q_feats = self.q_pos_embed(q_feats.transpose(0, 1)).transpose(0, 1)

        src = torch.cat([vqa_token, img_feats, q_feats], dim=1)
        vqa_mask = torch.zeros(B, 1, dtype=torch.bool, device=device)
        src_pad_mask = torch.cat([vqa_mask, img_pad_mask, Q_pad_mask], dim=1)

        memory = self.multimodal_encoder(src, src_key_padding_mask=src_pad_mask)
        return memory, src_pad_mask
    
    def forward(self, img_features, Q_indices, Q_pad_mask, E_indices, E_pad_mask, img_pad_mask):
        """ Full forward pass (mostly for compatibility, not used in this inference script) """
        device = img_features.device 
        memory, src_pad_mask = self.get_encoder_memory(img_features, Q_indices, Q_pad_mask, img_pad_mask, device)

        vqa_pooled_output = memory[:, 0]
        vqa_logits = self.vqa_head(vqa_pooled_output)

        # Skip full decoder for this script's purpose
        return vqa_logits, None