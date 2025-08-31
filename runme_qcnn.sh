#!bin/bash
eval "$('/mnt/fast/nobackup/users/as0150/anaconda/bin/conda' 'shell.bash' 'hook' 2> /dev/null)"

conda activate panns

#WORKSPACE="./workspaces/audioset_tagging"   # Default argument.
#echo $WORKSPACE



DATASET_DIR="/mnt/fast/nobackup/users/as0150/arshdeep/arshdeep/Dataset/GTZAN_Music/archive/Data/genres_original"

WORKSPACE="/mnt/fast/nobackup/users/as0150/arshdeep/GTZAN_music"


python3 /mnt/fast/nobackup/scratch4weeks/as0150/panns_transfer_to_gtzan-master/utils/features.py pack_audio_files_to_hdf5 --dataset_dir=$DATASET_DIR --workspace=$WORKSPACE

#PRETRAINED_CHECKPOINT_PATH= '/mnt/fast/nobackup/users/as0150/arshdeep/audioset_tagging_cnn/workspaces/audioset_tagging/checkpoints/main/sample_rate=32000,window_size=1024,hop_size=320,mel_bins=64,fmin=50,fmax=14000/data_type=full_train/QCnn14_pruned_75_980k_L1/loss_type=clip_bce/balanced=balanced/augmentation=mixup/batch_size=32/pooling_type=no_pooling,%20pooling_factor=1.0/920000_iterations.pth'


CUDA_VISIBLE_DEVICES=0 python3 /mnt/fast/nobackup/scratch4weeks/as0150/panns_transfer_to_gtzan-master/pytorch/main.py  train --dataset_dir=$DATASET_DIR --workspace=$WORKSPACE --holdout_fold=10 --model_type="Transfer_QCnn14" --loss_type=clip_nll --augmentation='mixup' --learning_rate=1e-4 --batch_size=32 --resume_iteration=0 --stop_iteration=50000 --cuda


#CUDA_VISIBLE_DEVICES=0 python3 /mnt/fast/nobackup/scratch4weeks/as0150/panns_transfer_to_gtzan-master/pytorch/main.py  train --dataset_dir=$DATASET_DIR --workspace=$WORKSPACE --holdout_fold=1 --model_type="Transfer_Cnn14" --pretrained_checkpoint_path=$PRETRAINED_CHECKPOINT_PATH --loss_type=clip_nll --augmentation='mixup' --learning_rate=1e-4 --batch_size=32 --resume_iteration=0 --stop_iteration=100000 --cuda

#####
#MODEL_TYPE="Transfer_Cnn13"
#PRETRAINED_CHECKPOINT_PATH="/vol/vssp/msos/qk/bytedance/workspaces_important/pub_audioset_tagging_cnn_transfer/checkpoints/main/sample_rate=32000,window_size=1024,hop_size=320,mel_bins=64,fmin=50,fmax=14000/data_type=full_train/Cnn13/loss_type=clip_bce/balanced=balanced/augmentation=mixup/batch_size=32/660000_iterations.pth"
#python3 /home/arshdeep/Fine_tuning_panns/panns_transfer_to_gtzan-master/pytorch/main.py train --dataset_dir=$DATASET_DIR --workspace=$WORKSPACE --holdout_fold=1 --model_type=$MODEL_TYPE --pretrained_checkpoint_path=$PRETRAINED_CHECKPOINT_PATH --freeze_base --loss_type=clip_nll --augmentation='mixup' --learning_rate=1e-4 --batch_size=32 --few_shots=10 --random_seed=1000 --resume_iteration=0 --stop_iteration=10000 

#python3 utils/plot_statistics.py 1 --workspace=$WORKSPACE --select=2_cnn13
