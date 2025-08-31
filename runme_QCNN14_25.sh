#!bin/bash
eval "$('./anaconda/bin/conda' 'shell.bash' 'hook' 2> /dev/null)"
conda activate panns


DATASET_DIR="./Dataset/GTZAN_Music/archive/Data/genres_original"  
WORKSPACE="./GTZAN_music_test" 

#echo $WORKSPACE

python3 ./QCNNs_transfer_to_audio_classification/utils/features.py pack_audio_files_to_hdf5 --dataset_dir=$DATASET_DIR --workspace=$WORKSPACE

#PRETRAINED_CHECKPOINT_PATH= '/mnt/fast/nobackup/users/as0150/arshdeep/audioset_tagging_cnn/workspaces/audioset_tagging/checkpoints/main/sample_rate=32000,window_size=1024,hop_size=320,mel_bins=64,fmin=50,fmax=14000/data_type=full_train/QCnn14_pruned_75_980k_L1/loss_type=clip_bce/balanced=balanced/augmentation=mixup/batch_size=32/pooling_type=no_pooling,%20pooling_factor=1.0/920000_iterations.pth'


CUDA_VISIBLE_DEVICES=0 python3 ./QCNNs_transfer_to_audio_classification/pytorch/main.py  train --dataset_dir=$DATASET_DIR --workspace=$WORKSPACE --holdout_fold=4 --model_type="Transfer_QCnn14_25" --loss_type=clip_nll --augmentation='mixup' --learning_rate=1e-4 --batch_size=32 --resume_iteration=0 --stop_iteration=50000 --cuda



