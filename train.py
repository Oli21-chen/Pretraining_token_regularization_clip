'''
pip install tensorboard==2.12.3
pip install protobuf==3.20.3

tensorboard --logdir=/data/olichen/clip/runs
'''
import os
import json
import random
from pathlib import Path
import math
from typing import List, Tuple, Dict, Optional
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from tqdm import tqdm
import matplotlib.pyplot as plt
import time
import sys

# Force Transformers to use offline mode (no internet access)
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

# Configuration
DATA_DIR = "/data/olichen/clip/data/Flikr8k"
MODEL_PATH = "/data/olichen/clip/clip-model"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# OUTPUT base (save models, results, tensorboard logs inside the clip folder)
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR  # this points to the clip/ directory where this script lives
SEED = 42 

# Set random seeds for reproducibility
torch.manual_seed(SEED)
random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ==================== Dataset Loading ====================

class Flickr8kDataset(Dataset):
    """Dataset class for Flickr8k image-text pairs"""
    
    def __init__(self, image_paths: List[str], captions: List[str], processor, transform=None):
        self.image_paths = image_paths
        self.captions = captions
        self.processor = processor
        self.transform = transform
        # Track how many captions this dataset instance truncated at tokenization
        self.truncated_count = 0
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # Load image
        image_path = self.image_paths[idx]
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            # Return a blank image if loading fails
            image = Image.new('RGB', (224, 224))
        
        if self.transform:
            image = self.transform(image)
        
        caption = self.captions[idx]
        
        # Determine the tokenizer/model max length (fallback to 77 for CLIP)
        max_len = None
        try:
            tokenizer = getattr(self.processor, 'tokenizer', None)
            if tokenizer is not None:
                max_len = getattr(tokenizer, 'model_max_length', None)
        except Exception:
            max_len = None
        if max_len is None:
            max_len = 77

        # Optionally count/truncate overly long captions to avoid model errors
        try:
            # Use tokenizer.encode to measure true token length without truncation
            tok = tokenizer.encode(caption, add_special_tokens=True, truncation=False)
            if len(tok) > int(max_len):
                self.truncated_count += 1
        except Exception:
            # If tokenizer.encode fails for any reason, continue and rely on
            # processor truncation below.
            pass

        # Process with CLIP processor. Enable truncation to ensure the resulting
        # input_ids respect the model's max_position_embeddings and avoid
        # ValueError during embedding lookup.
        processed = self.processor(
            text=[caption],
            images=[image],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=int(max_len),
        )
        
        return {
            'pixel_values': processed['pixel_values'].squeeze(0),
            'input_ids': processed['input_ids'].squeeze(0),
            'attention_mask': processed['attention_mask'].squeeze(0),
            'image_path': image_path,
            'caption': caption
        }


def load_flickr8k(data_dir: str) -> Tuple[List[str], List[str]]:
    """
    Load Flickr8k dataset.
    Expected structure:
    - data_dir/Flicker8k_Dataset/ (images)
    - data_dir/Flickr8k.token.txt or captions.txt (captions)
    """
    data_dir = Path(data_dir)
    
    # Find image directory (common names: Flicker8k_Dataset, Images, images)
    image_dirs = ['Flicker8k_Dataset', 'Flickr8k_Dataset', 'Images', 'images']
    image_dir = None
    for img_dir in image_dirs:
        potential_dir = data_dir / img_dir
        if potential_dir.exists():
            image_dir = potential_dir
            break
    
    if image_dir is None:
        # Try direct images in data_dir
        if any(data_dir.glob("*.jpg")) or any(data_dir.glob("*.png")):
            image_dir = data_dir
        else:
            raise FileNotFoundError(f"Could not find images in {data_dir}. Expected one of: {image_dirs}")
    
    # Find caption file (common names)
    caption_files = ['Flickr8k.token.txt', 'Flickr_8k.trainImages.txt', 'captions.txt', 'token.txt']
    caption_file = None
    for cap_file in caption_files:
        potential_file = data_dir / cap_file
        if potential_file.exists():
            caption_file = potential_file
            break
    
    if caption_file is None:
        raise FileNotFoundError(f"Could not find captions file in {data_dir}")
    
    # Load images
    image_paths = sorted([str(p) for p in image_dir.glob("*.jpg")] + 
                         [str(p) for p in image_dir.glob("*.png")])
    
    # Load captions - support multiple formats: CSV, tab, Flickr8k.token.txt
    image_to_captions = defaultdict(list)
    with open(caption_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # Skip header if present
            if line.lower().startswith('image,caption'):
                continue
            img_name, caption = None, None
            if '\t' in line:
                img_name, caption = line.split('\t', 1)
            elif ',' in line:
                img_name, caption = line.split(',', 1)
            elif ' ' in line:
                img_name, caption = line.split(' ', 1)
            if img_name is not None and caption is not None:
                # Remove trailing #idx in filename if present
                img_name = img_name.split('#')[0].strip()
                caption = caption.strip()
                if img_name:
                    image_to_captions[img_name].append(caption)
            else:
                continue
    
    # Create pairs (one image-caption pair per caption)
    image_paths_list = []
    captions_list = []
    
    for img_path in image_paths:
        img_name = Path(img_path).name
        if img_name in image_to_captions:
            for caption in image_to_captions[img_name]:
                image_paths_list.append(img_path)
                captions_list.append(caption)
        else:
            # If no caption found, use image name as placeholder
            image_paths_list.append(img_path)
            captions_list.append(f"An image: {img_name}")
    
    print(f"Loaded {len(image_paths_list)} image-caption pairs from {len(image_paths)} images")
    return image_paths_list, captions_list


def ensure_paths():
    """Check and print status of important paths (DATA_DIR, MODEL_PATH, OUTPUT_DIR).
    Attempt to auto-correct common typos for Flickr8k folder name.
    """
    global DATA_DIR, MODEL_PATH, OUTPUT_DIR
    # Resolve as Paths
    data_p = Path(DATA_DIR)
    model_p = Path(MODEL_PATH)

    # If the configured DATA_DIR doesn't exist, try some sensible fallbacks
    if not data_p.exists():
        alt = Path(str(data_p).replace('Flikr8k', 'Flickr8k'))
        if alt.exists():
            print(f"DATA_DIR does not exist: {data_p} -> using {alt}")
            DATA_DIR = str(alt)
            data_p = alt
        else:
            alt2 = BASE_DIR / 'data'
            if alt2.exists():
                print(f"DATA_DIR does not exist: {data_p} -> using {alt2}")
                DATA_DIR = str(alt2)
                data_p = alt2
            else:
                print(f"Warning: DATA_DIR {data_p} does not exist. Please check the path.")

    # Check model path
    if not model_p.exists():
        print(f"Warning: MODEL_PATH {model_p} does not exist. CLIP loading may fail. Expected local model files in this directory.")
    else:
        # If model dir exists, list files to help debugging missing preprocessor
        try:
            files = sorted([p.name for p in model_p.iterdir()])
            print(f"MODEL_PATH contents ({model_p}): {files}")
            if 'preprocessor_config.json' not in files:
                print("Note: 'preprocessor_config.json' not found in model dir; CLIPProcessor may fail to load.")
        except Exception:
            pass

    # Ensure output subdirs exist inside OUTPUT_DIR (clip/)
    outputs = OUTPUT_DIR / 'outputs'
    models = OUTPUT_DIR / 'models'
    runs = OUTPUT_DIR / 'runs'
    for d in (outputs, models, runs):
        d.mkdir(parents=True, exist_ok=True)

    return {
        'data_dir': data_p,
        'model_path': model_p,
        'outputs_dir': outputs,
        'models_dir': models,
        'runs_dir': runs,
    }


# ==================== Regularization Module ====================

class CLIPCollate:
    """Pads variable-length text tensors to batch max length for stacking."""
    def __init__(self, pad_token_id: int = 0):
        self.pad_token_id = pad_token_id

    def __call__(self, batch):
        # pixel values are already fixed-size tensors
        pixel_values = torch.stack([b['pixel_values'] for b in batch], dim=0)

        input_ids_list = [b['input_ids'] for b in batch]
        attn_list = [b['attention_mask'] for b in batch]
        max_len = max(x.size(0) for x in input_ids_list)

        def pad1d(x: torch.Tensor, pad_value: int) -> torch.Tensor:
            pad_len = max_len - x.size(0)
            if pad_len > 0:
                return F.pad(x, (0, pad_len), value=pad_value)
            return x

        input_ids = torch.stack([pad1d(x, self.pad_token_id) for x in input_ids_list], dim=0)
        attention_mask = torch.stack([pad1d(x, 0) for x in attn_list], dim=0)

        # keep paths/captions for potential debugging
        return {
            'pixel_values': pixel_values,
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'image_path': [b['image_path'] for b in batch],
            'caption': [b['caption'] for b in batch],
        }

class EntropyLayer(nn.Module):
    """
    Computes per-sample entropy from modality logits/features.

    The layer expects an input of shape [B, N, C]. In our usage N will often be 1
    (we pass a single feature vector per sample as [B, 1, C]). The output is the
    entropy per sample (shape [B, N]) measured in bits (base-2 log).
    """
    def __init__(self, eps: float = 1e-10, dropout: float = 0.0, temperature: float = 1.0):
        super().__init__()
        self.eps = eps
        self.temperature = temperature
        self.dropout = nn.Dropout(dropout) if dropout and dropout > 0.0 else nn.Identity()
        # Whether to apply LayerNorm across the last dimension of the
        # produced entropy (i.e. normalize across tokens). We use
        # functional.layer_norm at runtime so the sequence length can be
        # variable between batches.
        self.apply_layernorm = True
        self.layernorm_eps = 1e-5

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: [B, N, C] - input logits or features per modality

        Returns:
            entropy: [B, N] - entropy per sample (in bits)
        """
        # Apply optional dropout
        x = self.dropout(logits)
        # If temperature is provided, scale logits
        if self.temperature is not None and float(self.temperature) > 0.0 and float(self.temperature) != 1.0:
            x = x / float(self.temperature)

        # Compute softmax probabilities along the channel dimension
        probs = F.softmax(x, dim=-1)
        log_probs = torch.log2(probs + self.eps)
        entropy = -torch.sum(probs * log_probs, dim=-1)
        # Optionally apply LayerNorm across the last dimension (token dim).
        # Using F.layer_norm with normalized_shape=(entropy.size(-1),) lets
        # us handle variable-length token sequences without requiring a
        # fixed-size nn.LayerNorm instance in __init__.
        if self.apply_layernorm:
            # If entropy has shape [B, N], normalize over N for each sample
            # individually.
            entropy_norm = F.layer_norm(entropy, (entropy.size(-1),), eps=self.layernorm_eps)

        return entropy_norm, entropy

# ==================== Model Definitions ====================

class BaselineCLIPModel(nn.Module):
    """Baseline CLIP model for comparison

    Added option to use CLS pooled output (default) or mean-pooled token
    embeddings from the CLIP text encoder (non-CLS). Use the forward
    argument `use_text_cls=False` to enable mean-pooled token embeddings.
    """

    def __init__(self, base_model: CLIPModel,use_image_cls=True, use_text_cls=True):
        super().__init__()
        self.clip = base_model
        # Projection head for fine-tuning
        if use_image_cls:
            self.proj_head_img = nn.Linear(512, 512)
        else:
            self.proj_head_img = nn.Linear(768, 512)
        self.proj_head_text = nn.Linear(512, 512)

    def _get_text_token_embedding(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Return mean-pooled token embeddings from CLIP's text encoder.

        Args:
            input_ids: [B, L]
            attention_mask: [B, L]
        Returns:
            pooled: [B, hidden_dim]
        """
        # Use the underlying text model to obtain last_hidden_state
        # (shape [B, L, D]). The CLIPModel wrapper exposes `text_model`.
        outputs = self.clip.text_model(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden = outputs.last_hidden_state  # [B, L, D]

        # Attention-mask-aware mean pooling over tokens
        mask = attention_mask.unsqueeze(-1).to(last_hidden.dtype)  # [B, L, 1]
        sum_tokens = (last_hidden * mask).sum(dim=1)  # [B, D]
        lengths = mask.sum(dim=1).clamp(min=1e-6)  # [B, 1]
        pooled = sum_tokens / lengths
        return pooled

    def _get_image_token_embedding(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Return mean-pooled image token embeddings (exclude CLS) from CLIP's vision encoder.

        Args:
            pixel_values: [B, 3, H, W]
        Returns:
            pooled: [B, hidden_dim]
        """
        outputs = self.clip.vision_model(pixel_values=pixel_values)
        last_hidden = outputs.last_hidden_state  # [B, L, D] where L includes CLS token

        if last_hidden.size(1) <= 1:
            return self.clip.get_image_features(pixel_values=pixel_values)

        tokens = last_hidden[:, 1:, :]
        pooled = tokens.mean(dim=1)
        return pooled

    def forward(self, pixel_values, input_ids, attention_mask=None, use_text_cls: bool = True, use_image_cls: bool = True):
        """
        Args:
            pixel_values: [batch_size, 3, 224, 224]
            input_ids: [batch_size, seq_len]
            attention_mask: [batch_size, seq_len]
            use_text_cls: if True use CLIP's pooled text feature (CLS-like); if False use mean-pooled token embeddings
        Returns:
            image_embeddings: [batch_size, 512]
            text_embeddings: [batch_size, 512]
            reg_loss: scalar tensor (always 0 for baseline)
        """
        # Extract image features: either CLIP's pooled representation or token-pooled
        if use_image_cls:
            image_features = self.clip.get_image_features(pixel_values=pixel_values)
        else:
            image_features = self._get_image_token_embedding(pixel_values=pixel_values)

        # Extract text features: either CLIP's pooled representation or token-pooled
        if use_text_cls:
            text_features = self.clip.get_text_features(input_ids=input_ids, attention_mask=attention_mask)
        else:
            # Use token embeddings pooled by attention mask
            text_features = self._get_text_token_embedding(input_ids=input_ids, attention_mask=attention_mask)

        # Apply projection head
        image_embeddings = self.proj_head_img(image_features)
        text_embeddings = self.proj_head_text(text_features)

        # Normalize
        image_embeddings = F.normalize(image_embeddings, p=2, dim=1)
        text_embeddings = F.normalize(text_embeddings, p=2, dim=1)

        # No regularization loss for baseline
        reg_loss = torch.tensor(0.0, device=image_embeddings.device)

        return image_embeddings, text_embeddings, reg_loss


class RegularizedCLIPModel(nn.Module):
    """CLIP model with regularization module"""
    
    def __init__(self, base_model: CLIPModel,use_image_cls=True, use_text_cls=True):
        super().__init__()
        self.clip = base_model
        self.el_img = EntropyLayer(eps=1e-10, dropout=0.0, temperature=1.0)
        self.el_text = EntropyLayer(eps=1e-10, dropout=0.0, temperature=1.0)

        if use_image_cls:
            self.proj_head_img = nn.Linear(512, 512)
        else:
            self.proj_head_img = nn.Linear(768, 512)
        self.proj_head_text = nn.Linear(512, 512)
        
    def _get_text_token_embedding(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Return mean-pooled token embeddings from CLIP's text encoder (same logic as BaselineCLIPModel)."""
        outputs = self.clip.text_model(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden = outputs.last_hidden_state  # [B, L, D]
        token_entropy_norm, token_entropy = self.el_text(last_hidden)
        tokens = last_hidden + token_entropy_norm.unsqueeze(-1)  # [B, L, 1]

        mask = attention_mask.unsqueeze(-1).to(last_hidden.dtype)# [B, L, 1]
        sum_tokens = (tokens * mask).sum(dim=1)
        lengths = mask.sum(dim=1).clamp(min=1e-6)
        pooled = sum_tokens / lengths
        return pooled,token_entropy
    
    def _get_image_token_embedding(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Return mean-pooled image token embeddings (exclude CLS) from CLIP's vision encoder.

        Args:
            pixel_values: [B, 3, H, W]
        Returns:
            pooled: [B, hidden_dim]
        """
        # Use the underlying vision model to obtain last_hidden_state ([B, N+1, D])
        outputs = self.clip.vision_model(pixel_values=pixel_values)
        last_hidden = outputs.last_hidden_state  # [B, L, D] where L includes CLS token

        if last_hidden.size(1) <= 1:
            # Fallback: if no token dimension, try pooled features
            return self.clip.get_image_features(pixel_values=pixel_values)

        # Exclude CLS token (assumed at index 0) and mean-pool remaining patch tokens
        tokens = last_hidden[:, 1:, :]
        token_entropy_norm, token_entropy = self.el_img(tokens)

        output = (tokens + token_entropy_norm.unsqueeze(-1)).mean(dim=1) # B,D
        return output,token_entropy
    
    def forward(self, pixel_values, input_ids, attention_mask=None, use_text_cls: bool = True, use_image_cls: bool = True):
        """
        Args:
            pixel_values: [batch_size, 3, 224, 224]
            input_ids: [batch_size, seq_len]
            attention_mask: [batch_size, seq_len]
        Returns:
            image_embeddings: [batch_size, 512]
            text_embeddings: [batch_size, 512]
            reg_loss: scalar tensor (entropy-based only)
        """
        # Extract features from CLIP (pooled or token-pooled depending on flags)
        if use_image_cls:
            image_features = self.clip.get_image_features(pixel_values=pixel_values)
            img_for_imp = image_features.unsqueeze(1) if image_features.dim() == 2 else image_features
            img_te_norm, img_te = self.el_img(img_for_imp) # [B, L, 1]

            image_features = image_features + img_te_norm
        else:
            image_features,img_te = self._get_image_token_embedding(pixel_values=pixel_values)

        if use_text_cls:
            text_features = self.clip.get_text_features(input_ids=input_ids, attention_mask=attention_mask)
            txt_for_imp = text_features.unsqueeze(1) if text_features.dim() == 2 else text_features
            text_te_norm, text_te = self.el_text(txt_for_imp)

            text_features = text_features + text_te_norm

        else:
            text_features,text_te = self._get_text_token_embedding(input_ids=input_ids, attention_mask=attention_mask)

        ent_cat = torch.cat([img_te, text_te], dim=1)  # [B, 2]
        ent_flat = ent_cat.view(-1)

        reg_loss = torch.mean(torch.abs(ent_flat))
                
        image_embeddings = self.proj_head_img(image_features)
        text_embeddings = self.proj_head_text(text_features)

        image_embeddings_norm = F.normalize(image_embeddings, p=2, dim=1)
        text_embeddings_norm = F.normalize(text_embeddings, p=2, dim=1)

        return image_embeddings_norm, text_embeddings_norm, reg_loss


# ==================== Evaluation Metrics ====================

def compute_retrieval_metrics(image_embeddings: torch.Tensor, 
                               text_embeddings: torch.Tensor,
                               k_vals: List[int] = [1, 5, 10]) -> Dict[str, float]:
    """
    Compute recall@k metrics for image-to-text and text-to-image retrieval.
    
    Args:
        image_embeddings: [n_samples, embedding_dim]
        text_embeddings: [n_samples, embedding_dim]
        k_vals: list of k values for recall@k
    Returns:
        Dictionary with metrics
    """
    # Compute similarity matrix
    similarity = image_embeddings @ text_embeddings.t()  # [n_samples, n_samples]
    
    n_samples = similarity.shape[0]
    labels = torch.arange(n_samples, device=similarity.device)
    
    metrics = {}
    
    # Image-to-Text retrieval (I2T)
    _, i2t_ranks = similarity.topk(max(k_vals), dim=1)
    for k in k_vals:
        i2t_recall = (i2t_ranks[:, :k] == labels.unsqueeze(1)).any(dim=1).float().mean().item()
        metrics[f'i2t_recall@{k}'] = i2t_recall
    
    # Text-to-Image retrieval (T2I)
    _, t2i_ranks = similarity.topk(max(k_vals), dim=0)
    t2i_ranks = t2i_ranks.t()
    for k in k_vals:
        t2i_recall = (t2i_ranks[:, :k] == labels.unsqueeze(1)).any(dim=1).float().mean().item()
        metrics[f't2i_recall@{k}'] = t2i_recall
    
    return metrics


def evaluate_model(model: nn.Module, dataloader: DataLoader, 
                    processor: CLIPProcessor, device: torch.device,
                    use_regularizer: bool = False,
                    use_text_cls: bool = True,
                    use_image_cls: bool = True) -> Dict[str, float]:
    """Evaluate model on dataset"""
    model.eval()
    all_image_embeds = []
    all_text_embeds = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            pixel_values = batch['pixel_values'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            
            if use_regularizer and isinstance(model, RegularizedCLIPModel):
                image_emb, text_emb, _ = model(
                    pixel_values, 
                    input_ids, 
                    attention_mask, 
                    use_text_cls=use_text_cls, 
                    use_image_cls=use_image_cls
                    )
            else:
                # For baseline CLIP
                image_emb, text_emb, _ = model(
                    pixel_values, 
                    input_ids, 
                    attention_mask, 
                    use_text_cls=use_text_cls,
                    use_image_cls=use_image_cls
                    )
            
            all_image_embeds.append(image_emb.cpu())
            all_text_embeds.append(text_emb.cpu())
    
    all_image_embeds = torch.cat(all_image_embeds, dim=0)
    all_text_embeds = torch.cat(all_text_embeds, dim=0)
    
    metrics = compute_retrieval_metrics(all_image_embeds, all_text_embeds)
    return metrics


# ==================== Training ====================

def train_model(model: nn.Module,
               train_loader: DataLoader,
               val_loader: DataLoader,
               num_epochs: int = 10,
               lr: float = 1e-4,
               device: torch.device = DEVICE,
               model_name: str = "model",
               writer: Optional[SummaryWriter] = None,
               models_dir: Optional[Path] = None,
               use_text_cls: bool = True,
               use_image_cls: bool = True,
               resume: bool = False,
               resume_path: Optional[Path] = None) -> List[Dict]:
    """Train CLIP model (baseline or regularized)"""
    
    # Setup optimizer - unfreeze trainable parameters
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

    # Warmup + cosine scheduler (per-step)
    total_steps = max(1, len(train_loader) * num_epochs)
    warmup_steps = max(1, int(0.1 * total_steps))  # 10% warmup

    def lr_lambda(step: int):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    criterion = nn.CrossEntropyLoss()
    history = []
    
    best_val_recall = 0.0
    start_epoch = 0

    # Ensure models_dir exists
    if models_dir is None:
        models_dir = OUTPUT_DIR / 'models'
    models_dir.mkdir(parents=True, exist_ok=True)

    # Resume from checkpoint if requested
    if resume:
        ckpt_path = None
        if resume_path is not None:
            ckpt_path = Path(resume_path)
        else:
            candidate = models_dir / f'last_{model_name}.pth'
            if candidate.exists():
                ckpt_path = candidate

        if ckpt_path is not None and ckpt_path.exists():
            try:
                ckpt = torch.load(str(ckpt_path), map_location=device)
                model.load_state_dict(ckpt['model_state_dict'])
                if 'optimizer_state_dict' in ckpt:
                    try:
                        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
                    except Exception:
                        print(f"Warning: failed to load optimizer state from {ckpt_path}")
                if 'scheduler_state_dict' in ckpt:
                    try:
                        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
                    except Exception:
                        print(f"Warning: failed to load scheduler state from {ckpt_path}")

                start_epoch = int(ckpt.get('epoch', 0))
                best_val_recall = float(ckpt.get('best_val_recall', 0.0))
                history = ckpt.get('history', []) or []
                print(f"Resuming {model_name} training from checkpoint {ckpt_path} (epoch {start_epoch})")
            except Exception as e:
                print(f"Failed to load checkpoint {ckpt_path}: {e}")
                start_epoch = 0
    
    # If resuming, run epochs starting from start_epoch and execute num_epochs more
    for epoch in range(start_epoch, start_epoch + num_epochs):
        model.train()
        train_loss = 0.0
        train_task_loss = 0.0
        train_reg_loss = 0.0
        num_batches = 0
        
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            optimizer.zero_grad()
            
            pixel_values = batch['pixel_values'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            
            # Forward pass
            # NOTE: If you want to use non-CLS token embeddings during training, pass
            # use_text_cls=False and/or use_image_cls=False when calling train_model.
            if isinstance(model, RegularizedCLIPModel):
                image_emb, text_emb, reg_loss = model(pixel_values, input_ids, attention_mask, 
                                                      use_text_cls=use_text_cls, use_image_cls=use_image_cls)
            else:
                image_emb, text_emb, reg_loss = model(pixel_values, input_ids, attention_mask, use_text_cls=use_text_cls, use_image_cls=use_image_cls)
            
            # Compute contrastive loss
            logits_per_image = image_emb @ text_emb.t() * 100  # temperature scaling
            logits_per_text = logits_per_image.t()
            
            labels = torch.arange(len(image_emb), device=device)
            
            loss_i2t = criterion(logits_per_image, labels)
            loss_t2i = criterion(logits_per_text, labels)
            task_loss = (loss_i2t + loss_t2i) / 2
            
            total_loss = task_loss + reg_loss
            
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            
            train_loss += total_loss.item()
            train_task_loss += task_loss.item()
            train_reg_loss += reg_loss.item()
            num_batches += 1
        
        avg_train_loss = train_loss / num_batches
        avg_task_loss = train_task_loss / num_batches
        avg_reg_loss = train_reg_loss / num_batches
        
        # Validation
        val_metrics = evaluate_model(
            model, 
            val_loader, 
            None, 
            device, 
            use_regularizer=isinstance(model, RegularizedCLIPModel), 
            use_text_cls=use_text_cls, 
            use_image_cls=use_image_cls
            )
            
        val_recall = val_metrics['i2t_recall@1']
            
        history.append({
            'epoch': epoch + 1,
            'train_loss': avg_train_loss,
            'train_task_loss': avg_task_loss,
            'train_reg_loss': avg_reg_loss,
            **val_metrics
        })
        
        print(f"Epoch {epoch+1}/{num_epochs}:")
        print(f"  Train Loss: {avg_train_loss:.4f} (Task: {avg_task_loss:.4f}, Reg: {avg_reg_loss:.4f})")
        print(f"  Val I2T R@1: {val_metrics['i2t_recall@1']:.4f}, T2I R@1: {val_metrics['t2i_recall@1']:.4f}")
        print(f"  Val I2T R@5: {val_metrics['i2t_recall@5']:.4f}, T2I R@5: {val_metrics['t2i_recall@5']:.4f}")
        
        if val_recall > best_val_recall:
            best_val_recall = val_recall
            # Save best model
            save_path = models_dir / f'best_{model_name}.pth'
            torch.save(model.state_dict(), str(save_path))
            print(f"Saved best model to {save_path}")

        # Save last checkpoint (allow resuming later)
        last_ckpt = {
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'history': history,
            'best_val_recall': best_val_recall,
        }
        last_path = models_dir / f'last_{model_name}.pth'
        try:
            torch.save(last_ckpt, str(last_path))
        except Exception as e:
            print(f"Warning: failed to save checkpoint to {last_path}: {e}")

        # TensorBoard logging for this epoch
        if writer is not None:
            writer.add_scalar(f"train/{model_name}_loss", avg_train_loss, epoch + 1)
            writer.add_scalar(f"train/{model_name}_task_loss", avg_task_loss, epoch + 1)
            writer.add_scalar(f"train/{model_name}_reg_loss", avg_reg_loss, epoch + 1)
            # Log current learning rate to TensorBoard (use optimizer's param group)
            try:
                current_lr = optimizer.param_groups[0].get('lr', None)
                if current_lr is None:
                    # Fallback to scheduler reported lr
                    current_lr = scheduler.get_last_lr()[0] if hasattr(scheduler, 'get_last_lr') else None
                if current_lr is not None:
                    writer.add_scalar(f"train/{model_name}_lr", float(current_lr), epoch + 1)
            except Exception:
                pass
            for key, val in val_metrics.items():
                writer.add_scalar(f"val/{model_name}_{key}", val, epoch + 1)
    
    return history


# ==================== Plotting ====================

def plot_training_curves(baseline_history: List[Dict], regularized_history: List[Dict], 
                         save_path: str = "training_curves.png"):
    """Plot comparison of training curves between baseline and regularized models"""
    epochs = [h['epoch'] for h in baseline_history]
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Training Loss
    axes[0, 0].plot(epochs, [h['train_loss'] for h in baseline_history], 
                    label='Baseline', marker='o')
    axes[0, 0].plot(epochs, [h['train_loss'] for h in regularized_history], 
                    label='Regularized', marker='s')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Train Loss')
    axes[0, 0].set_title('Training Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Validation I2T R@1
    axes[0, 1].plot(epochs, [h['i2t_recall@1'] for h in baseline_history], 
                    label='Baseline', marker='o')
    axes[0, 1].plot(epochs, [h['i2t_recall@1'] for h in regularized_history], 
                    label='Regularized', marker='s')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Recall@1')
    axes[0, 1].set_title('Validation I2T Recall@1')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # Validation T2I R@1
    axes[0, 2].plot(epochs, [h['t2i_recall@1'] for h in baseline_history], 
                    label='Baseline', marker='o')
    axes[0, 2].plot(epochs, [h['t2i_recall@1'] for h in regularized_history], 
                    label='Regularized', marker='s')
    axes[0, 2].set_xlabel('Epoch')
    axes[0, 2].set_ylabel('Recall@1')
    axes[0, 2].set_title('Validation T2I Recall@1')
    axes[0, 2].legend()
    axes[0, 2].grid(True)
    
    # Validation I2T R@5
    axes[1, 0].plot(epochs, [h['i2t_recall@5'] for h in baseline_history], 
                    label='Baseline', marker='o')
    axes[1, 0].plot(epochs, [h['i2t_recall@5'] for h in regularized_history], 
                    label='Regularized', marker='s')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Recall@5')
    axes[1, 0].set_title('Validation I2T Recall@5')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # Validation T2I R@5
    axes[1, 1].plot(epochs, [h['t2i_recall@5'] for h in baseline_history], 
                    label='Baseline', marker='o')
    axes[1, 1].plot(epochs, [h['t2i_recall@5'] for h in regularized_history], 
                    label='Regularized', marker='s')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Recall@5')
    axes[1, 1].set_title('Validation T2I Recall@5')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    # Regularization Loss (only for regularized model)
    axes[1, 2].plot(epochs, [h['train_reg_loss'] for h in regularized_history], 
                    label='Regularized', marker='s', color='orange')
    axes[1, 2].set_xlabel('Epoch')
    axes[1, 2].set_ylabel('Reg Loss')
    axes[1, 2].set_title('Training Regularization Loss')
    axes[1, 2].legend()
    axes[1, 2].grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Training curves saved to {save_path}")
    plt.close()


def count_model_params(model: nn.Module) -> Tuple[int, int]:
    """Return (total_params, trainable_params) counts for a model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


# ==================== Main Experiment ====================

def main():
    """Main experiment comparing baseline CLIP vs regularized CLIP"""
    
    print("=" * 80)
    print("CLIP Ablation Study: Baseline vs Regularized")
    print("=" * 80)
    print(f"Device: {DEVICE}")
    print(f"Data directory: {DATA_DIR}")
    print(f"Model path: {MODEL_PATH}")
    
    # Check paths and prepare output dirs
    paths = ensure_paths()
    print("\nLoading CLIP model...")
    # Create a TensorBoard writer inside clip/runs with a timestamp
    timestamp = time.strftime('%Y%m%d-%H%M%S')
    writer = SummaryWriter(log_dir=str(paths['runs_dir'] / f"run-{timestamp}"))

    try:
        processor = CLIPProcessor.from_pretrained(MODEL_PATH, local_files_only=True)
        base_clip = CLIPModel.from_pretrained(MODEL_PATH, local_files_only=True)
        base_clip = base_clip.to(DEVICE)
    except Exception as e:
        print(f"Error loading CLIP model from {MODEL_PATH}: {e}")
        print("Make sure local model files exist. Continuing, but subsequent steps may fail.")
        processor = None
        base_clip = None

    # If processor or model failed to load, abort with clear instructions instead of crashing later
    if processor is None or base_clip is None:
        print("\nFatal: Failed to load CLIP processor and/or model. Cannot continue.")
        print("Please ensure the directory specified by MODEL_PATH contains the model and preprocessing files.")
        print("Expected files include: preprocessor_config.json, tokenizer.json, vocab.json, merges.txt, special_tokens_map.json, tokenizer_config.json")
        print(f"Current MODEL_PATH: {Path(MODEL_PATH).resolve()}")
        print("If you have the model in Hugging Face model hub and internet is available, you can set MODEL_PATH to the model id and remove 'local_files_only=True'.")
        sys.exit(1)
    
    # Load Flickr8k dataset
    print("\nLoading Flickr8k dataset...")
    image_paths, captions = load_flickr8k(DATA_DIR)
    
    # Split dataset (80% train, 10% val, 10% test)
    n_total = len(image_paths)
    n_train = int(0.8 * n_total)
    n_val = int(0.1 * n_total)
    
    indices = list(range(n_total))
    # Use a local RNG seeded for reproducibility (independent of global randomness)
    rng = random.Random(SEED)
    rng.shuffle(indices)
    train_indices = indices[:n_train]
    val_indices = indices[n_train:n_train+n_val]
    test_indices = indices[n_train+n_val:]
    
    train_dataset = Flickr8kDataset(
        [image_paths[i] for i in train_indices],
        [captions[i] for i in train_indices],
        processor
    )
    val_dataset = Flickr8kDataset(
        [image_paths[i] for i in val_indices],
        [captions[i] for i in val_indices],
        processor
    )
    test_dataset = Flickr8kDataset(
        [image_paths[i] for i in test_indices],
        [captions[i] for i in test_indices],
        processor
    )
    
    collate = CLIPCollate(pad_token_id=(processor.tokenizer.pad_token_id or 0))
    # Configurable batch size and num_workers
    BATCH_SIZE = 128 #64
    NUM_WORKERS = 32 # min(8, os.cpu_count() // 2 if hasattr(os, 'cpu_count') else 4)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, collate_fn=collate)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, collate_fn=collate)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, collate_fn=collate)
    
    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")
    
    # ==================== Train Baseline CLIP ====================
    print("\n" + "=" * 80)
    print("Training Baseline CLIP Model")
    print("=" * 80)
    
    # Create baseline model
    baseline_model = BaselineCLIPModel(base_clip).to(DEVICE)

    # Train CLIP end-to-end (from scratch comparison) — do NOT freeze parameters
    for param in baseline_model.parameters():
        param.requires_grad = True
    total_p, trainable_p = count_model_params(baseline_model)
    print(f"Baseline model params: total={total_p:,}, trainable={trainable_p:,}")
    
    baseline_history = train_model(
        baseline_model, train_loader, val_loader,
        num_epochs = 100, lr=1e-4, 
        device=DEVICE, model_name="baseline",
        writer=writer,
        models_dir=paths['models_dir']
    )
    
    # Load best baseline model (from clip/models)
    best_baseline_path = paths['models_dir'] / 'best_baseline.pth'
    if best_baseline_path.exists():
        baseline_model.load_state_dict(torch.load(str(best_baseline_path)))
        print(f"Loaded best baseline model from {best_baseline_path}")
    else:
        print(f"Warning: best_baseline.pth not found at {best_baseline_path}. Using last trained weights in memory.")
    
    # Placeholder when regularized training is disabled
    regularized_history = None
    
    # ==================== Train Regularized CLIP ====================
    print("\n" + "=" * 80)
    print("Training Regularized CLIP Model")
    print("=" * 80)
    
    # Create regularized model
    # Reload CLIP to avoid sharing weights with baseline
    base_clip2 = CLIPModel.from_pretrained(MODEL_PATH, local_files_only=True).to(DEVICE)
    regularized_model = RegularizedCLIPModel(base_clip2).to(DEVICE)

    for p in regularized_model.parameters():
        p.requires_grad = True
    total_p, trainable_p = count_model_params(regularized_model)
    print(f"Regularized model params: total={total_p:,}, trainable={trainable_p:,}")
    
    regularized_history = train_model(
        regularized_model, train_loader, val_loader,
        num_epochs = 100, lr=1e-4,
        device=DEVICE, model_name="regularized"
    )
    
    # Load best regularized model
    best_reg_path = paths['models_dir'] / 'best_regularized.pth'
    if best_reg_path.exists():
        regularized_model.load_state_dict(torch.load(str(best_reg_path), map_location=DEVICE))
        print(f"Loaded best regularized model from {best_reg_path}")
    else:
        print(f"Warning: best_regularized.pth not found at {best_reg_path}. Using last trained weights in memory.")
    
    # ==================== Final Evaluation on Test Set ====================
    print("\n" + "=" * 80)
    print("Final Evaluation on Test Set")
    print("=" * 80)
    
    baseline_metrics = evaluate_model(baseline_model, test_loader, processor, DEVICE, use_regularizer=False)
    regularized_metrics = evaluate_model(regularized_model, test_loader, processor, DEVICE, use_regularizer=True)
    
    print("\nBaseline CLIP Results:")
    for metric, value in baseline_metrics.items():
        print(f"  {metric}: {value:.4f}")
    
    print("\nRegularized CLIP Results:")
    for metric, value in regularized_metrics.items():
        print(f"  {metric}: {value:.4f}")
        if metric in baseline_metrics:
            improvement = value - baseline_metrics[metric]
            print(f"    Improvement: {improvement:+.4f} ({improvement/baseline_metrics[metric]*100:+.2f}%)")
    
    # ==================== Plot Training Curves ====================
    print("\n" + "=" * 80)
    print("Plotting Training Curves")
    print("=" * 80)
    
    outputs_dir = paths['outputs_dir']
    if regularized_history is not None:
        plot_training_curves(baseline_history, regularized_history, save_path=str(outputs_dir / 'training_curves.png'))
    else:
        plot_training_curves(baseline_history, baseline_history, save_path=str(outputs_dir / 'training_curves_baseline.png'))
    
    # ==================== Save Results ====================
    results = {
        'baseline_test_metrics': baseline_metrics,
        'regularized_test_metrics': regularized_metrics,
        'baseline_history': baseline_history,
        'regularized_history': regularized_history
    }
    
    results_path = paths['outputs_dir'] / 'ablation_results.json'
    with open(str(results_path), 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\n" + "=" * 80)
    print("Experiment completed!")
    print(f"Results saved to {results_path}")
    print(f"Training curves saved to {outputs_dir}")
    print(f"TensorBoard logs are at: {paths['runs_dir']} (writer run-{timestamp})")
    writer.flush()
    writer.close()
    print("=" * 80)


# if __name__ == "__main__":
#     # main()
