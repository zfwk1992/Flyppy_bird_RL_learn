"""把训练好的网络导成浏览器能直接读的裸权重（fp16）+ 一份形状元数据。

为什么不用 onnxruntime-web
--------------------------
这个 demo 是发到 LinkedIn 上的，首屏体积就是转化率。onnxruntime-web 的
wasm 运行时压缩后仍有好几 MB，而这个网络只有 3 个卷积 + 3 个线性层、
既没有 BatchNorm 也没有 Dropout，单次前向约 1230 万次乘加、每秒只要 7.5 次
（frame_skip=4，30fps）。手写前向完全跑得动，还省掉整个运行时。
`web/model/flappy_dqn_fp16.onnx` 留着不删 —— 它是这套权重的第三方可验证副本，
也是万一要换回 onnxruntime 的退路。

为什么是 fp16
-------------
体积减半（5.05 MB → 2.53 MB），而 300 组随机输入下 argmax 一次都没变过
（Q 值误差 8e-3，见 export_onnx.py）。浏览器端解回 fp32 再算，
精度只会比 fp16 推理更高。

用法（--ckpt 必须显式给出：网站换哪个模型由运行的人决定，不由脚本默认值决定）：
    python web/tools/export_weights.py --ckpt runs/base_s0/final.pt --name weights_base_s0_fp16.bin
        -> web/model/<name>                裸权重，按下面的顺序首尾相接
        -> web/model/weights-meta.js       每个张量的形状与字节偏移，以及来源和 sha256
"""
import argparse
import hashlib
import os
import re
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

from flappy import checkpoint                                   # noqa: E402

ap = argparse.ArgumentParser(description='导出网页用的 fp16 裸权重和元数据')
ap.add_argument('--ckpt', required=True,
                help='来源 checkpoint，例如 runs/base_s0/final.pt（相对仓库根目录或绝对路径）')
ap.add_argument('--name', default='weights_fp16.bin',
                help='输出的权重文件名，默认 weights_fp16.bin')
ap.add_argument('--out-dir', default=os.path.join(ROOT, 'web', 'model'),
                help='输出目录，默认 web/model')
args = ap.parse_args()

CKPT = args.ckpt if os.path.isabs(args.ckpt) else os.path.join(ROOT, args.ckpt)
BIN = os.path.join(args.out_dir, args.name)
META = os.path.join(args.out_dir, 'weights-meta.js')

# 元数据里只记相对仓库根目录的路径，不写本机绝对路径。
_rel = os.path.relpath(os.path.abspath(CKPT), ROOT)
SOURCE = (os.path.basename(CKPT) if _rel.startswith('..') else _rel).replace(os.sep, '/')

if os.path.exists(META):
    with open(META, encoding='utf-8') as f:
        _old = f.read()
    _m_file = re.search(r"^\s*file:\s*'([^']*)'", _old, re.M)
    _m_src = re.search(r"^\s*source:\s*'([^']*)'", _old, re.M)
    print('上一版元数据：file=%s  source=%s'
          % (_m_file.group(1) if _m_file else '?', _m_src.group(1) if _m_src else '(未记录)'))

# 顺序 = 前向顺序。改了这里必须同步改 web/nn.js 的解析顺序 ——
# 所以偏移量写进元数据由 JS 按名字取，而不是两边各数一遍。
ORDER = ['conv1.weight', 'conv1.bias', 'conv2.weight', 'conv2.bias',
         'conv3.weight', 'conv3.bias', 'fc.weight', 'fc.bias',
         'value.weight', 'value.bias', 'advantage.weight', 'advantage.bias']

net, cfg, ckpt = checkpoint.load_for_inference(CKPT, torch.device('cpu'))
sd = net.state_dict()
assert set(sd.keys()) == set(ORDER), sorted(sd.keys())

blobs, entries, offset = [], [], 0
for name in ORDER:
    t = sd[name].detach().cpu().numpy().astype(np.float16)
    blobs.append(t.tobytes())
    entries.append((name, list(t.shape), offset, t.size))
    offset += t.nbytes

with open(BIN, 'wb') as f:
    for b in blobs:
        f.write(b)
SHA256 = hashlib.sha256(b''.join(blobs)).hexdigest()

lines = [
    '/**',
    ' * 权重元数据（自动生成，勿手改）—— 由 web/tools/export_weights.py 导出。',
    ' *',
    f' * {args.name} 是这些张量按 `order` 首尾相接的 fp16 裸数据，',
    ' * `offset` 是字节偏移，`shape` 与 PyTorch 的 state_dict 完全一致：',
    ' *   卷积权重 (out, in, kh, kw)，线性权重 (out, in)。',
    ' * `source` 是导出时用的 checkpoint，`sha256` 是权重文件的哈希。',
    ' */',
    'export const WEIGHTS_META = {',
    f"  file: '{args.name}',",
    f"  source: '{SOURCE}',",
    f"  sha256: '{SHA256}',",
    f'  bytes: {offset},',
    f"  input: {{ channels: {cfg['frame_stack']}, h: {cfg['obs_w']}, w: {cfg['obs_h']} }},",
    f"  fcHidden: {cfg['fc_hidden']},",
    '  tensors: {',
]
for name, shape, off, n in entries:
    key = name.replace('.', '_')
    lines.append(f"    {key}: {{ shape: {shape}, offset: {off}, count: {n} }},")
lines += ['  },', '};', '']

with open(META, 'w', encoding='utf-8', newline='\n') as f:
    f.write('\n'.join(lines))

total = sum(n for _, _, _, n in entries)
print('checkpoint : %s (recent100_pipes=%.2f)'
      % (SOURCE, ckpt.get('recent100_pipes', float('nan'))))
print('sha256     : %s' % SHA256)
print('input      : (1, %d, %d, %d)' % (cfg['frame_stack'], cfg['obs_w'], cfg['obs_h']))
print('params     : %d  ->  %s  %.2f MB' % (total, BIN, offset / 1e6))
for name, shape, off, n in entries:
    print('  %-18s %-22s @%d' % (name, shape, off))
print('wrote', META)
