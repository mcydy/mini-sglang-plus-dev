from transformers import AutoTokenizer
t = AutoTokenizer.from_pretrained("/home/jeff/work/demo/Qwen3-4B-Instruct-2507")

base = "A B C D A B C D A B C D A B C D A B C D A B C D"
spec = "A B C C D C D A C D ..."  

b, s = t.encode(base), t.encode(spec)
for i, (x, y) in enumerate(zip(b, s)):
    if x != y:
        print("first diff at", i, "baseline=", x, "spec=", y)
        print("baseline ctx:", b[max(0,i-5):i+5])
        print("spec     ctx:", s[max(0,i-5):i+5])
        break
print("len:", len(b), len(s))
