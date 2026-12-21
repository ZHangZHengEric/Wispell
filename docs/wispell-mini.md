# Wispell-Mini-8B-A0.58B

Wispell-Mini 保留给约 7.99B 总参数、每 token 激活约 0.58B 的 MoE。系列从小到大为 Wispell-Nano、[Wispell-Micro](wispell-micro.md)、Wispell-Mini。

Mini 设计宽度 2048，共 20 层，32 个查询头、8 个 KV 头、每头 64 维。每三层滑窗接一层全局注意力。第一层使用宽度 5120 的稠密 FFN，其余 19 层各有 128 个路由专家和 1 个共享专家，每 token 选 4 个路由专家，单专家宽度 512。共享 16384 词表的输入输出权重。

这是目标规格。当前分组 MoE 实现尚不支持该首层与共享专家布局。四卡 8192 长度预训练使用 Micro。
