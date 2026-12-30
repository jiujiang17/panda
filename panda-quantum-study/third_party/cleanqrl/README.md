# CleanQRL 电路来源

- 上游仓库 [FhG-IISB/cleanqrl](https://github.com/FhG-IISB/cleanqrl)，提交 9140efb2fa5813f057e40a0c0f2481f3152ac528。
- [原文件](https://github.com/FhG-IISB/cleanqrl/blob/9140efb2fa5813f057e40a0c0f2481f3152ac528/cleanqrl/ppo_quantum_continuous_action.py) 在此目录原样保留，用作核对来源的快照，不单独运行。SHA-256 为 `e2762eaaee8882b44dc876efbb9058b28221dd5674032de6fcf4b9f94fe72809`。
- 保留该版本根目录的 [LICENSE](LICENSE) 和 [LICENSE.md](LICENSE.md)。引用或再分发时请一并保留。
- circuit.py 直接提取原文件中的 parameterized_quantum_circuit 函数，仅保留所需的 PennyLane 导入并补充出处。test_quantum.py 对比这两个函数的语法树。原训练器、Ray、W&B 和上游的环境包装均未接入。
- Panda 适配在 ../../quantum_layer.py 和 ../../policy.py 中进行。先压缩 13 维观测，保留原线路的 RY、RZ、环状 CNOT 及第 0 比特 Z 测量，再用带偏置的线性读出生成价值预测。
