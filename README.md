# GTZAN, ESC-50, RAVDESS classification finetuned on pruned Quaternion CNNs.

Music genre classification is a task to classify audio clips into genres such as jazz, classical, etc. GTZAN is a music genre dataset containing 1000 30-second audio clips with 10 genres. In this codebase, we fine-tune pruned QCNN14/QResNet38 [1] to build music classification systems.


## Dataset
Music Genre Classification (GTZAN) dataset can be downloaded from [here](http://marsyas.info/downloads/datasets.html).

Environmental sound classificartion (ESC-50) dataset can be downloaded from [here](https://github.com/karolpiczak/ESC-50).

Speech emotion recognition (RAVDESS) dataset can be downloaded from [here](https://zenodo.org/records/1188976).

## Run the code

**0. Prepare data** 

Download and upzip data, the data looks like:

<pre>
dataset_root
├── class 1  
├── class 2
├── class 3
├── ...
├── class n
</pre>


**1. Requirements** 

python 3.6 + pytorch 1.0

Please use [PANNs repository](https://github.com/qiuqiangkong/audioset_tagging_cnn): requirement.txt for setting up environment.

**2. Then simply run:**

$ Run the bash script ./run runme_xxxx_y.sh  

Here, y is (25, 50, 75) representing different pruning ratio, xxxx describes model (QCNN14, QResNet38).

Before runing above, 

(1) Modify the paths of dataset and your workspace.

(2) Modify QCNNs_transfer_to_gtzan-master/utils/config.py [clip_samples (length) and labels (include name of classes)]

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

Please change xxxx to 10 for GTZAN, 5 for ESC-50 and 4 for RAVDESS in util/features.py  : `'fold': np.arange(len(audio_names)) % xxxx + 1}`

## Checkpoint (QCNN14, QResNet38) download
[Link here](https://doi.org/10.5281/zenodo.16987715)

## Results

(will be uodated soon)
...
</pre>



# Citation
A Singh, V Abrol, Mark D. Plumbley, "Compressing Quaternion Convolutional Neural Networks for Audio Classification", under review (arXived version [link](https://arxiv.org/abs/2510.21388))
