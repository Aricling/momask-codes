###### 训练
## 训练最早的RVQ启动代码
python train_vq.py \
    --name rva_original \
    --gpu_id 3 \
    --dataset_name t2m \
    --batch_size 256 \
    --num_quantizers 6  \
    --max_epoch 50 \
    --quantize_dropout_prob 0.2 \
    --gamma 0.05

## 训练masked transformer启动命令
python train_t2m_transformer.py --name mtrans_wi_clip_pooling_fted --gpu_id 4 --dataset_name t2m --batch_size 64 --vq_name rvq_nq6_dc512_nc512_noshare_qdp0.2

## 训练Residual Transformer启动命令
python train_res_transformer.py --name rtrans_wi_clip_pooling_fted  --gpu_id 2 --dataset_name t2m --batch_size 64 --vq_name rvq_nq6_dc512_nc512_noshare_qdp0.2 --cond_drop_prob 0.2 --share_weight


###### 评估
## 评估RVQ重建能力
python eval_t2m_vq.py --gpu_id 4 --name rva_original --dataset_name t2m --ext rvq_original

## 评估Text2motion生成能力
python eval_t2m_trans_res.py --res_name tres_nlayer8_ld384_ff1024_rvq6ns_cdp0.2_sw --dataset_name t2m --name t2m_nlayer8_nhead6_ld384_ff1024_cdp0.1_rvq6ns --gpu_id 4 --cond_scale 4 --time_steps 10 --ext evaluation
