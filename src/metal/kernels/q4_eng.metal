// 引擎用的搬移 kernel（前面接 q4_base.metal）。grid：n 個執行緒，一個執行緒 16 個位元組
kernel void q4_copy(device const uint4 *s [[buffer(0)]], device uint4 *d [[buffer(1)]], uint i [[thread_position_in_grid]]) { d[i] = s[i]; }
