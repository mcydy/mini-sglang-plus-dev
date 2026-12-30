# offload缓存卸载 
L1 GPU页放不下时，不直接丢，而是 D2H 备份到主机内存L2；以后同前缀请求回来，再 H2D 搬回，避免重跑 prefill。
L2 主机内存也放不下时，同样不直接丢，存到远端分布式存储 L3；以后直接从 L3 读取搬回，彻底避免重跑 prefill。

---

##  安装mooncake
```
uv pip install --upgrade mooncake-transfer-engine --index-url https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple
```

##  配置mooncake环境变量
```
export MOONCAKE_MASTER=127.0.0.1:50051
export MOONCAKE_TE_META_DATA_SERVER=P2PHANDSHAKE
export MOONCAKE_PROTOCOL=tcp              # 默认是 rdma
export MOONCAKE_GLOBAL_SEGMENT_SIZE=1gb   # 单机先调小
export MOONCAKE_DEVICE=""
export MOONCAKE_LOCAL_HOSTNAME=127.0.0.1
export MOONCAKE_LOCAL_BUFFER_SIZE=128mb
export MC_STORE_MEMCPY=1
```

## 启动mooncake
```
mooncake_master \
  --enable_http_metadata_server=true \
  --http_metadata_server_host=127.0.0.1 \
  --http_metadata_server_port=8080 \
  --metrics_port=9003
```

## 启动sglang
```
python -m minisgl   --model /home/jeff/work/demo/Qwen3-4B-Instruct-2507   \
					--port 1919 \
					--memory-ratio 0.5  \
					--attention-backend fa   \
					--cuda-graph-max-bs 16  \
					--page-size 16 \
					--num-pages 64
```
## 开启l2/l3
```
tscheduler.py 开关
```
## 测试l2
```
bash test_localhost_l2_easy.sh
bash test_localhost_l2.sh run
```
## 测试l3
```
bash test_mooncake.sh run
```
