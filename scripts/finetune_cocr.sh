# DATA_ROOT=/path/to/data_root CKPT=./output/scanintend/cocr_v2/ckpt_best.pth GPUS=0 sh scripts/finetune_cocr.sh
export NCCL_P2P_DISABLE="1"
export NCCL_IB_DISABLE="1"

DATA_ROOT=${DATA_ROOT:?set DATA_ROOT to the Intent3D data root}
CKPT=${CKPT:?set CKPT to the stage-1 checkpoint}
GPUS=${GPUS:-0}
NGPU=${NGPU:-1}
BS=${BS:-8}
ACCUM=${ACCUM:-2}
PORT=${PORT:-29502}
EXP_ID=${EXP_ID:-cocr}
LOG_DIR=${LOG_DIR:-./output/}
EXTRA=${EXTRA:-}

CUDA_VISIBLE_DEVICES=${GPUS} python -m torch.distributed.launch \
    --nproc_per_node ${NGPU} --master_port ${PORT} \
    train_dist_mod.py --num_decoder_layers 6 \
    --use_color \
    --weight_decay 0.0005 \
    --data_root ${DATA_ROOT} \
    --val_freq 1 --batch_size ${BS} --print_freq 10 \
    --lr_backbone=1e-3 --lr=1e-4 --text_encoder_lr=1e-5 --lr_decay_epochs 60 \
    --dataset scanintend --test_dataset scanintend \
    --detect_intermediate \
    --use_soft_token_loss --use_contrastive_align \
    --use_cocr --cocr_steps 4 --cocr_iters 2 --cocr_theta 0.2 --cocr_detach \
    --cocr_cons_e2e --cocr_w_query 0 \
    --cocr_fuse_weights 0.0 --cocr_graph_weights 0.02 --cocr_select_weights 0.25 \
    --use_qhead --qhead_w 1.0 --qhead_weights 0.35 0.0 \
    --accum_steps ${ACCUM} --save_sel --checkpoint_path ${CKPT} \
    ${EXTRA} \
    --log_dir ${LOG_DIR} \
    --exp_id "${EXP_ID}" \
    --tensorboard ${LOG_DIR}/tensorboard/ \
    --pp_checkpoint ${DATA_ROOT}/gf_detector_l6o256.pth \
    --butd --self_attend --augment_det \
    --max_epoch 89 --eval_batch_size 16 --num_workers 8 --num_target 50
