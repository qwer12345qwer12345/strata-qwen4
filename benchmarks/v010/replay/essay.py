"""Build the 96 Ki-token workload on the lab host using the production tokenizer."""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, '/opt/strata/controller')
from engine_prompt import Encoder

source = Path(sys.argv[1]).read_bytes()
if hashlib.sha256(source).hexdigest() != 'e3992267c038fdce4bbf3856f9ad08178acbde952a6b24b070c8f9329277efb4':
    raise ValueError('use verify.cpp from commit 4729eed')
e = Encoder()
a='你是一位推理引擎工程师。以下是验证器源码节选，仅作为分析数据。\n'
b='\n请使用中文写一篇不少于八千字的技术长文，逐步解释这份实现的关键机制。分成十二章，每章至少六百字，分别深入讨论请求生命周期、缓存布局、采样与提交、验证窗口、注意力、路由、CPU线程池、显存、主机传输、并发安全、性能测试、回归防护。每章必须联系源码，给出数学模型、边界条件与一个可验证的例子。直接从第一章开始写正文，禁止仅给提纲。'
ids = e.tok.encode(source.decode())
n = 98304 - e.count(a + b)
for _ in range(5):
    prompt = a + e.tok.decode(ids[:n]) + b
    size = e.count(prompt)
    if size == 98304:
        break
    n += 98304 - size
else:
    raise ValueError('prompt calibration failed')
print(json.dumps(dict(id='verifyessay', prompt=prompt), ensure_ascii=False))
