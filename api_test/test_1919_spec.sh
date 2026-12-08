curl http://127.0.0.1:1919/v1/chat/completions   -H "Content-Type: application/json"   -d '{
       "model": "/home/jeff/work/demo/Qwen3-4B-Instruct-2507",
       "messages": [{"role":"user","content":"请重复下面内容：A B C D A B C D A B C D A B C D A B C D"}],
       "temperature": 0.0,
       "top_p": 1.0,
       "top_k": 1,
       "max_tokens": 64
     }'
