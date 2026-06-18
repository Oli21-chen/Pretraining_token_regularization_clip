"""
Train baseline CLIP model and save metrics.
This script reuses utilities from train.py so keep both files in the same folder.
"""
import time
import sys
from pathlib import Path

# ensure local train.py is importable
sys.path.append(str(Path(__file__).resolve().parent))
import train as tr
from torch.utils.tensorboard import SummaryWriter


def main():
    paths = tr.ensure_paths()
    timestamp = time.strftime('%Y%m%d-%H%M%S')
    writer = SummaryWriter(log_dir=str(paths['runs_dir'] / f"baseline-{timestamp}"))

    # Load processor and CLIP model
    try:
        processor = tr.CLIPProcessor.from_pretrained(tr.MODEL_PATH, local_files_only=True)
        base_clip = tr.CLIPModel.from_pretrained(tr.MODEL_PATH, local_files_only=True).to(tr.DEVICE)
    except Exception as e:
        print(f"Error loading CLIP model: {e}")
        raise

    # Load dataset and dataloaders
    image_paths, captions = tr.load_flickr8k(tr.DATA_DIR)
    n_total = len(image_paths)
    n_train = int(0.8 * n_total)
    n_val = int(0.1 * n_total)

    indices = list(range(n_total))
    rng = tr.random.Random(tr.SEED)
    rng.shuffle(indices)
    train_indices = indices[:n_train]
    val_indices = indices[n_train:n_train+n_val]

    train_dataset = tr.Flickr8kDataset([image_paths[i] for i in train_indices], [captions[i] for i in train_indices], processor)
    val_dataset = tr.Flickr8kDataset([image_paths[i] for i in val_indices], [captions[i] for i in val_indices], processor)

    collate = tr.CLIPCollate(pad_token_id=(processor.tokenizer.pad_token_id or 0))
    BATCH_SIZE = 256
    NUM_WORKERS = 32
    USE_TEXT_CLS = False
    USE_IMAGE_CLS = False

    train_loader = tr.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, collate_fn=collate)
    val_loader = tr.DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, collate_fn=collate)

    # Instantiate baseline model
    baseline_model = tr.BaselineCLIPModel(
        base_clip,
        use_image_cls = USE_IMAGE_CLS, 
        use_text_cls = USE_TEXT_CLS
        ).to(tr.DEVICE)
    for p in baseline_model.parameters():
        p.requires_grad = True

    total_p, trainable_p = tr.count_model_params(baseline_model)
    print(f"Baseline model params: total={total_p:,}, trainable={trainable_p:,}")

    # Report truncation diagnostics
    try:
        print(f"Train captions truncated at tokenization: {train_dataset.truncated_count}")
        print(f"Val captions truncated at tokenization: {val_dataset.truncated_count}")
    except Exception:
        pass

    history = tr.train_model(
        baseline_model, train_loader, val_loader,
        num_epochs=100, lr=1e-4, 
        device=tr.DEVICE, model_name="baseline",
        writer=writer, models_dir=paths['models_dir'],
        use_text_cls = USE_TEXT_CLS,
        use_image_cls = USE_IMAGE_CLS,
        resume=False,
        # resume_path
    )

    # Save history
    out_path = paths['outputs_dir'] / 'baseline_history.json'
    with open(str(out_path), 'w') as f:
        tr.json.dump(history, f, indent=2)
    print(f"Baseline training finished. History saved to {out_path}")
    writer.flush(); writer.close()


if __name__ == '__main__':
    main()
