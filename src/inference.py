import torch
import torch.nn.functional as F
import numpy as np
import os

# Import from our new modules
from src.model_definitions import SOTA_VQA_E_Model, Config
from src.utils import text_to_indices, decode_tokens

def load_vqa_model(checkpoint_path, mappings, device):
    """ Loads model architecture, updates config with vocab size, and loads weights. """
    
    # Create a config instance
    config = Config()
    
    # Update config instance with dynamic values from JSON
    for key, value in mappings['config'].items():
        setattr(config, key, value)
    
    # Derive UNK_IDX from the loaded mappings
    config.UNK_IDX = mappings['word_to_idx'].get(config.UNK_TOKEN, 1) # Default to 1 if not found
    
    # Initialize model with the populated config
    model = SOTA_VQA_E_Model(config)
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint path not found: {checkpoint_path}")

    # Load the state dict
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Handle both new (dict) and old (only state_dict) checkpoint formats
    state_dict = checkpoint.get('model_state_dict', checkpoint)
    
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, config


def run_vqa_inference(model, config, mappings, features_np, question_text, device, top_p=0.9, temperature=1.0):
    """ Runs VQA prediction (Top-5) and autoregressive explanation generation. """
    
    model.eval()
    w2i = mappings['word_to_idx']
    i2w = mappings['idx_to_word']
    i2a = mappings['idx_to_ans']
    
    # --- 1. Process Inputs ---
    k = features_np.shape[0]
    # Padded feature array must have size P (from config)
    padded_features_np = np.zeros((config.P, config.IMG_FEATURE_DIM), dtype=np.float32)
    
    # Truncate if k > P, else pad
    num_features_to_use = min(k, config.P)
    padded_features_np[:num_features_to_use, :] = features_np[:num_features_to_use, :]
    
    img_features = torch.tensor(padded_features_np).unsqueeze(0).to(device)
    
    # Create mask for padded regions
    img_pad_mask = torch.zeros((1, config.P), dtype=torch.bool, device=device)
    img_pad_mask[0, num_features_to_use:] = True 

    q_indices = text_to_indices(
        question_text, w2i, config.MAX_SEQ_LEN,
        config.START_IDX, config.END_IDX, config.UNK_IDX
    ).unsqueeze(0).to(device)
    
    q_pad_mask = (q_indices == config.PAD_IDX)
    
    # --- 2. Encoder Run (VQA + Memory) ---
    with torch.no_grad():
        memory, src_pad_mask = model.get_encoder_memory(
            img_features, q_indices, q_pad_mask, img_pad_mask, device
        )
        
        # VQA Prediction
        vqa_pooled_output = memory[:, 0]
        vqa_logits = model.vqa_head(vqa_pooled_output) # (1, N_answers)

        # Get Top 5 VQA Predictions
        vqa_probs = F.softmax(vqa_logits, dim=-1)
        top_k = 5
        top_probs, top_indices = torch.topk(vqa_probs, k=top_k, dim=-1)
        
        # Format the results
        top_vqa_predictions = []
        for i in range(top_k):
            # JSON keys are strings
            answer_idx_str = str(top_indices[0, i].item())
            answer = i2a.get(answer_idx_str, "Unknown")
            probability = top_probs[0, i].item()
            top_vqa_predictions.append({"Answer": answer, "Probability": f"{probability*100:.2f}%"})
        
        vqa_answer = top_vqa_predictions[0]["Answer"]

        # --- 3. Autoregressive Decoding with TOP-P Sampling ---
        generated_indices = torch.full(
            (1, 1), config.START_IDX, dtype=torch.long, device=device
        )
        
        finished_seq = torch.tensor([False], dtype=torch.bool, device=device)
        
        for _ in range(config.MAX_SEQ_LEN - 1):
            if finished_seq.all():
                break
                
            tgt_embed = model.vqe_embed(generated_indices)
            tgt_embed = model.vqe_pos_embed(tgt_embed.transpose(0, 1)).transpose(0, 1)
            
            tgt_len = generated_indices.size(1)
            tgt_mask = model.generate_square_subsequent_mask(tgt_len).to(device)

            vqe_output = model.vqe_decoder(
                tgt=tgt_embed, memory=memory, tgt_mask=tgt_mask,
                memory_key_padding_mask=src_pad_mask
            )
            
            prediction_logits = model.vqe_fc_decode(vqe_output[:, -1, :])

            # Top-P Sampling Logic
            logits = prediction_logits / temperature
            sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
            sorted_indices_to_remove[:, 0] = 0
            indices_to_remove = torch.zeros_like(logits, dtype=torch.bool).scatter_(
                dim=-1, index=sorted_indices, src=sorted_indices_to_remove
            )
            logits[indices_to_remove] = float('-inf')
            probs = F.softmax(logits, dim=-1)
            predicted_idx = torch.multinomial(probs, num_samples=1)

            current_finished = (predicted_idx.squeeze(1) == config.END_IDX)
            
            if not finished_seq.item():
                generated_indices = torch.cat([generated_indices, predicted_idx], dim=1)
                finished_seq = finished_seq | current_finished
            else:
                break

    # --- 4. Decode Explanation ---
    explanation_text = decode_tokens(
        generated_indices, i2w, 
        config.START_IDX, config.END_IDX, config.UNK_TOKEN
    )

    # Return the Top-1 Answer, the Explanation, and the list of Top 5 dicts
    return vqa_answer, explanation_text, top_vqa_predictions