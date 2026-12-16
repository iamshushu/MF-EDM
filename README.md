# MF-EDM

**Graph-based Multimodal Fusion and Emotional Dynamics Modeling for Emotion Recognition in Conversation**

[Sooyeon Hwang](https://iamshushu.github.io/)<sup>1</sup>, Eunseong Kwon<sup>2</sup>, Gahgene Gweon<sup>1,2</sup> (corresponding author)<br>
<sup>1</sup> Interdisciplinary Program in Artificial Intelligence, Seoul National University<br>
<sup>2</sup> Department of Intelligence and Information, Seoul National University<br>
`{sooyeoni, eskwon, ggweon}@snu.ac.kr`

**Interspeech 2026 · Oral** · [Paper](https://www.isca-archive.org/interspeech_2026/hwang26_interspeech.html) · [Results](#main-results) · [Setup](#setup) · [Training and evaluation](#training-and-evaluation) · [Citation](#citation)

## Overview

MF-EDM combines text, audio and visual features for each utterance. It then uses two graphs to model how a speaker's emotions persist over time and how other speakers influence them. The classifier predicts an emotion for each utterance.

![MF-EDM architecture with multimodal fusion and two graphs for emotional dynamics](https://github.com/user-attachments/assets/147c4599-2e90-4559-93d4-26a93e4c479b)

## Main results

Single run with seed `67137`. Both metrics are percentages.

| Dataset | Weighted F1 | Accuracy |
|---|---:|---:|
| IEMOCAP | 74.24 | 74.49 |
| MELD | 67.40 | 68.77 |
| K-MIND | 74.48 | 77.24 |
| M3ED | 55.05 | 56.15 |

<details>
<summary>Comparison with reimplemented baselines</summary>

All baselines were reimplemented under the same experimental settings.

| Models              | IEMOCAP w-F1 | IEMOCAP Acc | MELD w-F1 | MELD Acc | K-MIND w-F1 | K-MIND Acc | M3ED w-F1 | M3ED Acc |
|---------------------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| MMGCN               | 65.35 | 65.00 | 59.57 | 60.46 | 72.39 | 77.12 | 46.85 | 50.15 |
| MM-DFN              | 68.27 | 69.07 | 58.69 | 61.57 | 70.21 | 76.19 | 50.90 | 52.46 |
| M3Net               | 69.41 | 69.44 | 65.54 | 66.51 | 73.98 | 76.79 | 50.43 | 52.92 |
| GraphSmile          | 71.36 | 71.60 | 66.61 | 67.59 | 73.62 | 76.37 | 52.37 | 54.51 |
| **MF-EDM (Ours)**   | **74.24** | **74.49** | **67.40** | **68.77** | **74.48** | **77.24** | **55.05** | **56.15** |

</details>

## Setup

Run the commands from the repository root. The reference environment uses Python 3.8.20, PyTorch 2.4.1, CUDA 12.1 and PyTorch Geometric 2.6.1.

```bash
git clone https://github.com/iamshushu/MF-EDM.git
cd MF-EDM
conda create -n mf_edm python=3.8.20 -y
conda activate mf_edm
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python train.py --help
```

For the original Linux environment, see [environment.yml](environment.yml). After activating that environment, install the packages in [requirements.txt](requirements.txt) as well. The training script imports `torch_geometric`, `fvcore`, `thop` and `torchinfo` at startup.

## Data preparation

The [data loader](dataloader.py) reads pre-extracted features. Prepare only the files for the dataset you want to run. The repository does not include the features or trained weights.

| Dataset | Directory | Required files |
|---|---|---|
| [IEMOCAP](https://sail.usc.edu/iemocap/) | `IEMOCAP_features/` | `IEMOCAP_features.pkl` and `iemocap_features_roberta.pkl` |
| [MELD](https://github.com/SenticNet/MELD) | `MELD_features/` | `MELD_features_raw1.pkl` and `meld_features_roberta.pkl` |
| K-MIND | `KMIND_features/` | `KMIND_features_normalized.pkl` |
| [M3ED](https://github.com/AIM3-RUC/RUCM3ED) | `M3ED_features/` | `M3ED_features.pkl` |

See [M3Net](https://github.com/feiyuchen7/M3NET) and [GraphSmile](https://github.com/lijfrank/GraphSmile) for the feature releases used in this work. M3ED follows the [RUCM3ED release](https://github.com/AIM3-RUC/RUCM3ED). K-MIND features are available upon request.

## Training and evaluation

Choose one script. Each sets the model and graph parameters for its dataset. [train.py](train.py) sets the seed to `67137`.

| Dataset | Training command | Checkpoint read by `--testing` |
|---|---|---|
| IEMOCAP | `bash scripts/train_iemocap.sh` | `best_model_IEMOCAP.pth` |
| MELD | `bash scripts/train_meld.sh` | `best_model_MELD.pth` |
| K-MIND | `bash scripts/train_kmind.sh` | `best_model_KMIND.pth` |
| M3ED | `bash scripts/train_m3ed.sh` | `best_model_M3ED.pth` |

**Reading the log.** Each epoch reports `test_acc` and `test_fscore`. The final `F-Score` is the highest test weighted F1 across epochs. For a validation-selected comparison, choose the epoch on a separate development split and evaluate once on the held-out test set.

**Checkpoint availability.** The current training loop saves a new best checkpoint only when test w-F1 reaches 74.1 for IEMOCAP, 67.4 for MELD or 74.0 for K-MIND. It does not automatically save an M3ED checkpoint. Check that the file belongs to the intended run before evaluating.

**Evaluating a checkpoint.** Place the matching file in the repository root and add `--testing` to the Python command inside the corresponding script. The shell scripts do not forward extra arguments. For example, with the [IEMOCAP settings](scripts/train_iemocap.sh) and a saved checkpoint, run

```bash
test -f best_model_IEMOCAP.pth && \
python -u train.py --base-model GRU --dropout 0.5 --lr 0.0001 --batch-size 32 --epochs 60 \
  --multi_modal --mm_fusion_mthd concat_DHT --modals avl --Dataset IEMOCAP --norm BN \
  --num_L 6 --num_K 3 --window_spk 10 --window_spk_f -1 --window_dir 1 --window_dir_f -1 \
  --epsilon2 1 --epsilon 1 --use_speaker bh --multimodal_node both --graph_type both \
  --directed_edge avl --single_edge '' --testing
```

This prints accuracy, weighted F1, the classification report and the confusion matrix. The script also writes intermediate features to `saved_features/`.

<details>
<summary>Graph and evaluation options</summary>

| Argument            | Description                                                                                                   | Paper notation |
|---------------------|-----------------------------------------------------------------------------------------------------------------|-----------------|
| `--modals`          | Modalities to use for fusion: `'a'` (audio), `'v'` (visual), `'l'` (language). Use combinations like `'avl'`.   | {t, a, v} |
| `--multi_modal`     | Enable multimodal input using text, audio, and visual features.                                                 | — |
| `--num_L`           | Number of EIGNN layers.                                                                                          | L<sup>I</sup> |
| `--num_K`           | Number of ECGNN layers.                                                                                         | L<sup>C</sup> |
| `--window_spk`      | Past window size for EIGNN.                                                                                      | P<sup>I</sup> |
| `--window_spk_f`    | Future window size for EIGNN.                                                                                   | F<sup>I</sup> |
| `--window_dir`      | Past window size for ECGNN.                                                                                      | P<sup>C</sup> |
| `--window_dir_f`    | Future window size for ECGNN.                                                                                   | F<sup>C</sup> |
| `--epsilon`         | Residual scaling factor for ECGNN.                                                                               | ε<sub>C</sub> |
| `--epsilon2`        | Residual scaling factor for EIGNN.                                                                               | ε<sub>I</sub> |
| `--use_speaker`     | Type of speaker embedding in the graph.                                                                          | speaker embedding |
| `--multimodal_node` | Multimodal anchor node used in the model: `'EIG'`, `'ECG'`, or `'both'`.                                        | h<sup>m</sup> |
| `--graph_type`      | Which Stage-2 GNN(s) feed the classifier: `'EIG'`, `'ECG'`, or `'both'`.                                        | EIGNN / ECGNN |
| `--directed_edge`   | Applies directed intra-utterance edges into the multimodal anchor node for selected modalities: `'a'`, `'v'`, `'l'`. | {h<sup>x</sup> → h<sup>m</sup>} |
| `--single_edge`     | Restrict to a single edge type: `'intra'` (intra-utterance only).                                               | Ek edge types |
| `--testing`         | Run in test mode using a pre-trained model checkpoint.                                                          | — |
| `--overhead`        | Run FLOP / memory / time analysis (only valid with `--testing`).                                                | — |

</details>

## Citation

```bibtex
@inproceedings{hwang2026mfedm,
  title     = {{MF-EDM}: Graph-based Multimodal Fusion and Emotional Dynamics Modeling for Emotion Recognition in Conversation},
  author    = {Hwang, Sooyeon and Kwon, Eunseong and Gweon, Gahgene},
  booktitle = {Interspeech},
  year      = {2026}
}
```
