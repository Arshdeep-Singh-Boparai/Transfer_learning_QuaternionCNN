#!bin/bash
eval "$('./anaconda/bin/conda' 'shell.bash' 'hook' 2> /dev/null)"
conda activate panns

DATASET_DIR="./Dataset/GTZAN_Music/archive/Data/genres_original"  
WORKSPACE="./GTZAN_music_test" 

#echo $WORKSPACE

python3 ./QCNNs_transfer_to_audio_classification/utils/features.py pack_audio_files_to_hdf5 --dataset_dir=$DATASET_DIR --workspace=$WORKSPACE


CUDA_VISIBLE_DEVICES=0 python3 ./QCNNs_transfer_to_audio_classification/pytorch/main.py  train --dataset_dir=$DATASET_DIR --workspace=$WORKSPACE --holdout_fold=4  --model_type="Transfer_QResNet38_75" --loss_type=clip_nll --augmentation='mixup' --learning_rate=1e-4 --batch_size=16 --resume_iteration=0 --stop_iteration=50000 --cuda



