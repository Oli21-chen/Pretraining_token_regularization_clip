"""
Compare baseline and regularized models by loading saved checkpoints and computing test metrics.
"""
import sys
from pathlib import Path
import time

sys.path.append(str(Path(__file__).resolve().parent))
import train as tr


def main():
    paths = tr.ensure_paths()

    # Load processor
    try:
        processor = tr.CLIPProcessor.from_pretrained(tr.MODEL_PATH, local_files_only=True)
    except Exception as e:
        print(f"Error loading processor: {e}")
        raise

    # Prepare test dataset
    image_paths, captions = tr.load_flickr8k(tr.DATA_DIR)
    n_total = len(image_paths)
    n_train = int(0.8 * n_total)
    n_val = int(0.1 * n_total)

    indices = list(range(n_total))
    rng = tr.random.Random(tr.SEED)
    rng.shuffle(indices)
    test_indices = indices[n_train+n_val:]

    test_dataset = tr.Flickr8kDataset([image_paths[i] for i in test_indices], [captions[i] for i in test_indices], processor)
    collate = tr.CLIPCollate(pad_token_id=(processor.tokenizer.pad_token_id or 0))
    BATCH_SIZE = 128
    NUM_WORKERS = 4
    USE_IMAGE_CLS = True
    USE_TEXT_CLS = True

    # Diagnostic: report how many captions were truncated by the tokenizer
    try:
        print(f"Test captions truncated at tokenization: {test_dataset.truncated_count}")
    except Exception:
        pass

    test_loader = tr.DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, collate_fn=collate)

    # Load baseline model and evaluate
    baseline_clip = tr.CLIPModel.from_pretrained(tr.MODEL_PATH, local_files_only=True).to(tr.DEVICE)
    # Ensure we instantiate with the same token/CLS settings used during training
    # (train_baseline.py sets USE_IMAGE_CLS = False, USE_TEXT_CLS = False)
    baseline_model = tr.BaselineCLIPModel(
        baseline_clip, 
        use_image_cls=USE_IMAGE_CLS, 
        use_text_cls=USE_TEXT_CLS,
        ).to(tr.DEVICE)
    best_baseline_path = paths['models_dir'] / 'best_baseline_cls_1e4.pth'
    if best_baseline_path.exists():
        baseline_model.load_state_dict(tr.torch.load(str(best_baseline_path), map_location=tr.DEVICE))
        print(f"Loaded baseline checkpoint from {best_baseline_path}")
    else:
        print(f"Warning: baseline checkpoint not found at {best_baseline_path}")

    # Make sure evaluation uses the same CLS/token pooling flags as training
    baseline_metrics = tr.evaluate_model(
        baseline_model,
        test_loader,
        processor,
        tr.DEVICE,
        use_regularizer=False,
        use_text_cls=USE_TEXT_CLS,
        use_image_cls=USE_IMAGE_CLS,
    )

    # Load regularized model and evaluate
    reg_clip = tr.CLIPModel.from_pretrained(tr.MODEL_PATH, local_files_only=True).to(tr.DEVICE)
    # Match the same CLS usage as training to keep projection head shapes consistent``
    reg_model = tr.RegularizedCLIPModel(
        reg_clip, 
        use_image_cls=USE_IMAGE_CLS, 
        use_text_cls=USE_TEXT_CLS,
        ).to(tr.DEVICE)
    
    best_reg_path = paths['models_dir'] / 'best_regularized_cls_1e4_2.pth'
    if best_reg_path.exists():
        reg_model.load_state_dict(tr.torch.load(str(best_reg_path), map_location=tr.DEVICE))
        print(f"Loaded regularized checkpoint from {best_reg_path}")
    else:
        print(f"Warning: regularized checkpoint not found at {best_reg_path}")

    reg_metrics = tr.evaluate_model(
        reg_model,
        test_loader,
        processor,
        tr.DEVICE,
        use_regularizer=True,
        use_text_cls=USE_TEXT_CLS,
        use_image_cls=USE_IMAGE_CLS,
    )

    # Print comparison
    print("\nBaseline CLIP Results:")
    for k, v in baseline_metrics.items():
        print(f"  {k}: {v:.4f}")

    print("\nRegularized CLIP Results:")
    for k, v in reg_metrics.items():
        print(f"  {k}: {v:.4f}")
        if k in baseline_metrics:
            diff = v - baseline_metrics[k]
            pct = (diff / baseline_metrics[k] * 100) if baseline_metrics[k] != 0 else 0.0
            print(f"    Improvement: {diff:+.4f} ({pct:+.2f}%)")

    # Save to outputs
    results = {
        'baseline_test_metrics': baseline_metrics,
        'regularized_test_metrics': reg_metrics
    }
    out_path = paths['outputs_dir'] / 'ablation_results.json'
    with open(str(out_path), 'w') as f:
        tr.json.dump(results, f, indent=2)
    print(f"Comparison saved to {out_path}")


if __name__ == '__main__':
    main()
