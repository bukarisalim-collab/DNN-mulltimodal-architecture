# Multimodal deep learning: classifying movies from posters and plot descriptions

A movie's genre can be guessed from its poster, from its plot description, or from both. This project builds neural
networks that combine the two, and tests how best to do it: which pretrained encoders to use, how to fuse image and
text, whether unlabelled data helps, and whether self-supervised pretraining helps.

The data is the IMDB four-genre dataset (action, comedy, horror, romance), with a poster and a plot description per
movie. I built it as a semester project in a deep learning course at the University of Agder (UiA), spring 2026.

## Main result

Pretrained CLIP encoders, trained on images and text together, clearly beat a separate image model (ResNet-18) and
text model (DistilBERT): **85.6% vs. 75.5%** validation accuracy, and the gap holds for every fusion method tested.

| Encoders | Poster only | Plot only | **Poster + plot** | Macro-F1 |
|---|---|---|---|---|
| ResNet-18 (image) + DistilBERT (text) | 65.5% | 65.5% | **75.5%** | 0.69 |
| CLIP ViT-B/32 (image and text) | 85.6% | 71.9% | **85.6%** | 0.83 |

Validation accuracy after 20 epochs on 139 held-out movies (one movie is about 0.7 percentage points). For the
single-input columns, the same trained model is evaluated with the other input set to zero.

![Validation accuracy, loss, macro-F1 and confusion matrices for both encoder setups](docs/part_a_backbone_comparison.png)

## Findings

- **Combining poster and plot helps, but not always.** With ResNet-18 + DistilBERT, using both inputs raised
  accuracy from 65.5% to 75.5%. With CLIP, the poster alone already reached 85.6%, and adding the plot gave no further
  gain.
- **The fusion method matters less than the encoders.** Five ways of combining image and text, each trained with three
  random seeds, all land between 72% and 80% with the baseline encoders and between 85% and 88% with CLIP. A small graph
  network that exchanges information between the two inputs (`early_gnn`) had the highest mean on both, but the
  differences are mostly within the spread between seeds.

  ![Fusion methods: mean best accuracy and final-epoch accuracy with spread over three seeds](docs/part_b_fusion_comparison.png)

- **Semi-supervised learning never took effect in this setup.** The method only uses an unlabelled movie when the model
  is at least 90% confident, and no prediction reached that threshold, so the results equal plain supervised training.
  Accuracy grew from 29.5% with 5–10% of the labels (the same as predicting one genre for everything) to 57.6% with
  20% and about 66% with all labels. A lower threshold would be the next thing to try.
- **Self-supervised pretraining did not help on this small dataset.** Contrastive pretraining followed by fine-tuning
  reached 69.1%, against 72.7% for the same model trained from scratch. The gap is five movies on one seed, so it is not
  evidence that pretraining hurts, only that it gave no benefit here.

**About the data:** the original dataset has 1,000 movies, but 308 of them have no poster. Most of those are romance or
comedy, so filling them with blank images would let a model learn "blank image = romance or comedy". The results above
therefore use only the 692 movies that have a poster (250 horror, 239 action, 110 comedy, 93 romance), and report
macro-F1, which weights every genre equally, alongside accuracy.

## What the project covers

The work is split into four stages, each building on the one before:

1. **Multimodal embeddings** (`part_a_multimodal_embeddings.py`): encode each poster and plot into vectors with either
   ResNet-18 + DistilBERT or CLIP, then train a classifier on the combined vectors.
2. **Fusion strategies** (`part_b_fusion_comparison.py`): early fusion (join the vectors before classifying), late
   fusion (classify each input separately and combine the predictions), CLIP-style similarity fusion, and two small
   graph neural networks that pass information between the image and the text representation.
3. **Semi-supervised learning** (`part_c_semisupervised.py`): train with only part of the labels, and use the model's
   own confident predictions on unlabelled movies (pseudo-labelling) plus consistency training on augmented text.
4. **Self-supervised pretraining** (`part_d_selfsupervised.py`): first train the encoders contrastively, so that a
   movie's poster and plot end up close together and unrelated pairs far apart, without using any labels. Then
   fine-tune on the genre labels, and compare with a model trained from scratch.

Two tuning scripts run grid searches over the hyperparameters for stages 1–2 and 3–4, over several random seeds.

## Tools

Python, PyTorch, torchvision, Hugging Face Transformers (DistilBERT, CLIP), scikit-learn, pandas, matplotlib.

## Dataset

The dataset is not included in the repo. Place these next to the scripts, or in the folder above them:
- `IMDB_four_genre_larger_plot_description.csv` (columns `movie_id`, `description`, `genre`)
- `IMDB four_genre_posters/` (one poster per movie, named `<movie_id>.jpg`, in one subfolder per genre)

The scripts find the dataset automatically; use `--data-dir` to point to another folder.
To reproduce the results above, keep only the rows of the CSV whose movie has a poster.

## How to run

```bash
pip install -r requirements.txt

# quick checks on 256 movies, 1 epoch
python part_a_multimodal_embeddings.py --backbone baseline --max-samples 256 --epochs 1
python part_a_multimodal_embeddings.py --backbone clip --max-samples 256 --epochs 1
python part_b_fusion_comparison.py --compare-backbones --max-samples 256 --epochs 1
python part_c_semisupervised.py --max-samples 256 --epochs 1
python part_d_selfsupervised.py --max-samples 256 --pretrain-epochs 1 --finetune-epochs 1

# all four stages in sequence on the whole dataset (about 1 hour on a V100 GPU)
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
