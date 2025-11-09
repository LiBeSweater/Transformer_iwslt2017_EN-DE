 #!/bin/bash

 # 定义压缩包路径和目标解压目录
 COMPRESSED_FILE="../data/iwslt2017-en-de.tar.gz"
 TARGET_DIR="../data/"

 if [ ! -f "$COMPRESSED_FILE" ]; then
     echo "错误：未找到数据集压缩包！请将 iwslt2017-en-de.tar.gz 放入 data/ 目录下。"
     exit 1  # 退出脚本
 fi

 mkdir -p "$TARGET_DIR"

 echo "正在解压数据集到 $TARGET_DIR ..."
 tar -zxvf "$COMPRESSED_FILE" -C "$TARGET_DIR"  # -C：指定解压到的目录

 if [ $? -eq 0 ]; then  # $? 是上一条命令的返回值，0表示成功
     echo "数据集解压完成！"
 else
     echo "错误：解压失败，请检查压缩包是否损坏。"
     exit 1
 fi

# 训练base过程
python -u ../src/train.py --save_dir ../results/run_base --patience 10

## 消融
#python -u ../src/train.py --save_dir ../results/run_disable_layernorm_FFN1024 --disable_layernorm
#python -u ../src/train.py --save_dir ../results/run_disable_FFN --disable_FFN
#python -u ../src/train.py --save_dir ../results/run_disable_posenc --disable_posenc
#python -u ../src/train.py --save_dir ../results/run_disable_multiatten --n_heads 1
#python -u ../src/train.py --save_dir ../results/run_disable_residual --disable_residual
#
## FFNdim比较
#python -u ../src/train.py --save_dir ../results/run_base_FFN512 --patience 10 --d_ff 512
#python -u ../src/train.py --save_dir ../results/run_base_FFN2048 --patience 10 --d_ff 2048
