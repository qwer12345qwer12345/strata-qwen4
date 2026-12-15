import json
d = json.load(open('/Users/a1111/Documents/deepseek-harness/default-workspace/refs/qwen4-official/golden/golden.json'))
out = []
for k, v in d.items():
    p = v['probe']
    g = v['video_grid_thw']
    out.append(' '.join([k, str(p['n']), repr(p['fps']), str(p['w']), str(p['h']), str(v['num_frames_sampled']), str(g[0]), str(g[1]), str(g[2]), str(v['frame_seqlen'])]))
    out.append('IDX ' + ' '.join(map(str, v['sampled_indices'])))
    out.append('TS ' + ' '.join(repr(t) for t in v['timestamps']))
open('/Users/a1111/Documents/deepseek-harness/default-workspace/refs/qwen4-official/golden/plan_fixture.txt', 'w').write('\n'.join(out) + '\n')
print('written')