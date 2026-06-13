python train_net.py  --config-file configs/deliver_multimodal.yaml --num-gpus 4 --dist-url auto OUTPUT_DIR output/deliver_multimodal DATASETS.DELIVER_ROOT /data/LuxiLi/DELIVER DATASETS.DELIVER_QWEN_LABELS datasets/deliver_qwen_train.json  

python train_net.py  --config-file configs/deliver_multimodal.yaml --num-gpus 4 --dist-url auto --eval-only OUTPUT_DIR output/deliver_multimodal/eval MODEL.WEIGHTS output/deliver_multimodal/model_final.pth DATASETS.DELIVER_QWEN_LABELS datasets/deliver_qwen_train.json  

python train_net.py  --config-file configs/deliver_multimodal.yaml --num-gpus 4 --dist-url auto --eval-only OUTPUT_DIR output/deliver_multimodal/eval_rgbd MODEL.WEIGHTS output/deliver_multimodal/model_final.pth MODEL.MULTIMODAL.MODALS "['img','depth']" DATASETS.DELIVER_MODALS "['img','depth']"

python train_net.py --config-file configs/deliver_multimodal.yaml --num-gpus 1 --dist-url auto OUTPUT_DIR output/deliver_img_only 


