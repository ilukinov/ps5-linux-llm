import json,time,urllib.request,sys,os
# usage: ask.py PROMPTFILE MAXTOKENS [cache]
mid=json.load(urllib.request.urlopen("http://localhost:8082/v1/models"))["data"][0]["id"]
text=open(sys.argv[1]).read()
body={"model":mid,"messages":[{"role":"user","content":text}],"max_tokens":int(sys.argv[2]),"temperature":0,"cache_prompt":len(sys.argv)>3}
t=time.time()
r=json.load(urllib.request.urlopen(urllib.request.Request("http://localhost:8082/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"})))
tm=r.get("timings",{})
print(f"{time.time()-t:.1f}s prompt {tm.get('prompt_n')} @ {tm.get('prompt_per_second',0):.0f} tok/s, cached {tm.get('cache_n')}, decode {tm.get('predicted_n')} @ {tm.get('predicted_per_second',0):.1f} tok/s")
print(r["choices"][0]["message"]["content"][:300].replace("\n"," "))
