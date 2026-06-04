# Node Classification With Missing Features

This project runs node classification experiments on DGL graph datasets after masking node features with NaN and applying an imputation method.

## Environment

Recommended Python version:

```powershell
python --version
```

Use Python 3.10 or newer.

Install the Python dependencies:

```powershell
pip install torch numpy scikit-learn dgl torch-geometric
```

If you need a CUDA-enabled PyTorch build, install PyTorch from the official selector first, then install the remaining packages:

```powershell
pip install numpy scikit-learn dgl torch-geometric
```

The main dependencies are:

- `torch`
- `dgl`
- `torch-geometric`
- `numpy`
- `scikit-learn`

## Data

The code expects DGL graph files under `data` by default:

```text
data/tolokers
data/reddit
data/weibo
data/questions
data/yelp
```

Supported dataset names:

```text
tolokers, reddit, weibo, questions, yelp
```

By default, experiments use `split_id=0`.

## Fixed Experiment Settings

These values are fixed in `main.py` and are not command-line parameters:

```text
missing_ratio = 0.995
dropout = 0.1
hidden = 32
lr = 0.005
```

The default device is `cuda`. If CUDA is unavailable, the code automatically falls back to CPU.

## Run

From the project root:

```powershell
cd E:\src
python main.py --dataset tolokers --model gcn --seed 0
```

Run another supported dataset:

```powershell
python main.py --dataset reddit --model gcn --seed 0
```

Useful optional arguments:

```powershell
python main.py --dataset tolokers --model gcn --seed 0 --epochs 200 --split_id 0
```

Available models:

```text
gat, gcn, graphsage, mlp, node2vec, lp
```

Run the structure-only Node2Vec baseline with an MLP classifier:

```powershell
python main.py --dataset tolokers --model node2vec --seed 0
```

Run the label propagation baseline:

```powershell
python main.py --dataset tolokers --model lp --seed 0
```

For the Node2Vec baseline only, edges are converted to an undirected, self-loop-free graph. Other models, including LP, use the original loaded graph structure.

Available missing types:

```text
feature, node
```

Available imputation methods:

```text
zero
```
