# GTZAN, ESC-50, RAVDESS classification finetuned on pruned Quaternion CNNs.

Music genre classification is a task to classify audio clips into genres such as jazz, classical, etc. GTZAN is a music genre dataset containing 1000 30-second audio clips with 10 genres. In this codebase, we fine-tune pruned QCNN14/QResNet38 [1] to build music classification systems.


## Dataset
GTZAN dataset can be downloaded from [here](http://marsyas.info/downloads/datasets.html).

ESC-50 dataset can be downloaded from [here](https://github.com/karolpiczak/ESC-50).

RAVDESS dataset can be downloaded from [here](https://zenodo.org/records/1188976).

## Run the code

**0. Prepare data** 

Download and upzip data, the data looks like:

<pre>
dataset_root
├── blues (100 files)
├── classical (100 files)
├── country (100 files)
├── disco (100 files)
├── hiphop (100 files)
├── jazz (100 files)
├── metal (100 files)
├── pop (100 files)
├── reggae (100 files)
└── rock (100 files)
</pre>

Similarly for ESC-50 and RAVDESS datasets.

**1. Requirements** 

python 3.6 + pytorch 1.0

Please use [PANNs repository](https://github.com/qiuqiangkong/audioset_tagging_cnn): requirement.txt for setting up environment.

**2. Then simply run:**

$ Run the bash script ./run runme_xxxx_y.sh  

Here, y is (25, 50, 75) representing different pruning ratio, xxxx describes model (QCNN14, QResNet38).

Before runing above, 

(1) Modify the paths of dataset and your workspace.

(2) Modify QCNNs_transfer_to_gtzan-master/utils/config.py [clip_samples and labels]

```
Edit `pytorch/models.py` →  to specify checkpoint path and sorted index path:  
- `checkpoint_path_qcnn14 = './980000_iterations.pth'`  
- `checkpoint_path_qresnet = './920000_iterations.pth'`  
- `path = os.path.join(repo_path, 'sorted_index','out','QCnn14','op')`
- `path_to_qresent_sorted_index = os.path.join(repo_path, 'sorted_index','out','QResNet38','op')`
```
(3) runme_xxxx_y.sh script will run feature extraction, save the features into workspace, then train (fine-tune) the pruned model for the underlying dataset.

## Model
A pruned Quaternion CNN14 and Quaternion ResNet38, pruned at 'p' ={0.25,0.50,0.75} is fine-tuned. We use 10-fold cross validation for GTZAN classification, 5-fold cross validation for ESC-50, 4-fold cross validation for RAVDESS.

## Checkpoint download
[Link here]()

## Results

------------------------------------
...
</pre>

## Reference

[GTZAN]
[ESC-50]
[RAVDESS]
[PANNs]


# Citation
Under review...
