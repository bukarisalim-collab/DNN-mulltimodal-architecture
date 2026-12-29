# Multimodal deep learning: classifying movies from posters and plot descriptions

A movie's genre can be guessed from its poster, from its plot description, or from both. This project builds neural
networks that combine the two, and tests how best to do it: which pretrained encoders to use, how to fuse image and
text, and how to learn when only part of the data is labelled.

The data is 1,000 movies from IMDB, each with a poster and a plot description, split evenly over four genres: action,
comedy, horror and romance. I built it as a semester project in a deep learning course at the University of Agder
(UiA), spring 2026.

## Main result

Using both the poster and the plot works better than either one alone, and pretrained CLIP encoders, which were trained
on images and text together, clearly beat separate image and text models.

| Encoders | Poster only | Plot only | **Poster + plot** |
|---|---|---|---|
| ResNet-18 (image) + DistilBERT (text) | 0.58 | 0.69 | **0.76** |
| CLIP ViT-B/32 (image and text) | 0.75 | 0.70 | **0.87** |

Validation accuracy after 20 epochs on 200 held-out movies (four classes, so guessing gives 0.25). For the
single-modality columns, the same trained model is evaluated with the other input set to zero.

![Validation accuracy, loss, macro-F1 and confusion matrices for both encoder setups](docs/part_a_backbone_comparison.png)

## What the project covers

The work is split into four stages, each building on the one before:

1. **Multimodal embeddings** (`part_a_multimodal_embeddings.py`): encode each poster and plot into vectors with either
   ResNet-18 + DistilBERT or CLIP, then train a classifier on the combined vectors. Includes the image-only and
   text-only comparison above.
2. **Fusion strategies** (`part_b_fusion_comparison.py`): compare ways of combining the two modalities: early fusion
   (join the vectors before classifying), late fusion (classify each modality separately and combine the predictions),
   CLIP-style similarity fusion, and two small graph neural networks that pass information between the image and the
   text representation.
3. **Semi-supervised learning** (`part_c_semisupervised.py`): train with only 5–50% of the labels, and use the model's
   own confident predictions on unlabelled movies (pseudo-labelling) plus consistency training on augmented text.
4. **Self-supervised pretraining** (`part_d_selfsupervised.py`): first train the encoders contrastively, so that a
   movie's poster and plot end up close together and unrelated pairs far apart, without using any labels. Then
   fine-tune on the genre labels.

Two tuning scripts run grid searches over the hyperparameters for stages 1–2 and 3–4, over several random seeds.

## Tools

Python, PyTorch, torchvision, Hugging Face Transformers (DistilBERT, CLIP), scikit-learn, pandas, matplotlib.

## Dataset

The dataset is not included in the repo. Place these next to the scripts, or in the folder above them:
- `IMDB_four_genre_larger_plot_description.csv` (columns `movie_id`, `description`, `genre`)
- `IMDB four_genre_posters/` (one poster per movie, named `<movie_id>.jpg`, in one subfolder per genre)

The scripts find the dataset automatically; use `--data-dir` to point to another folder.

## How to run

```bash
pip install -r requirements.txt

# quick checks on 256 movies, 1 epoch
python part_a_multimodal_embeddings.py --backbone baseline --max-samples 256 --epochs 1
python part_a_multimodal_embeddings.py --backbone clip --max-samples 256 --epochs 1
python part_b_fusion_comparison.py --compare-backbones --max-samples 256 --epochs 1
python part_c_semisupervised.py --max-samples 256 --epochs 1
python part_d_selfsupervised.py --max-samples 256 --pretrain-epochs 1 --finetune-epochs 1

# all four stages in sequence on 512 movies (about 30–45 min on a GPU)
bash run_all_experiments.sh
```

`plot_metrics.py` turns the saved metrics of each stage into figures.

### Hyperparameter tuning

Grid search over both encoder setups and all fusion methods:

```bash
python hyperparameter_tuning_ab.py \
  --compare-backbones \
  --run-part-a --run-part-b \
  --fusion-methods early late clip early_gnn late_gnn \
  --max-samples -1 \
  --epochs 6 \
  --seeds 42,1337,2026
```

Outputs are saved under `tuning_runs/<timestamp>/`:
- `all_trials_summary.csv`: all trial metrics and configs
- `best_configs.json`: best config per backbone/method
- `run_args.json`: full CLI config used for reproducibility
- `report.md`: readable ranked summary and best-per-method configs

Useful controls:
- `--max-trials-part-a 0 --max-trials-part-b 0`: run full grids (default)
- Set max trials to cap search if needed, e.g. `--max-trials-part-b 150`
- Customize search spaces, e.g. `--embed-dims 64,128,256 --lrs 0.001,0.0003,0.0001`
- Control printed ranking depth with `--top-k-summary 5`

`hyperparameter_tuning_cd.py` does the same for the semi-supervised and self-supervised stages.
