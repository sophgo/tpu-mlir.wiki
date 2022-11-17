本文介绍[TPU-MLIR](https://github.com/sophgo/tpu-mlir)的开发方向，包括主要目标、开发计划等等

## 主要目标

- 保持定期同步最新的[llvm-project](https://github.com/llvm/llvm-project)
- 持续维护高质量、易测试和文档化的功能模块
- 支持深度学习框架：ONNX、TFLite、Caffe
- 持续支持各种各样的神经网络模型，比如resnet、yolo、ssd、bert等等
- 持续跟踪最新的MLIR编译器技术，并有效的应用到本工程中
- 支持各种各样的芯片类型，特别是算能的TPU芯片，包括BM1684X、BM1684、CV18XX、Athena2等等
- 保证充分发挥芯片的性能，以及高精度，特别是INT8量化模型
- 支持各种有利于开发的便捷工具，方便调试或提升开发效率



## 开发计划

``` mermaid
gantt
dateformat YYYY-MM
title  计划【2022-2023】

section 芯片支持
支持1684X : done, crit, task_chip, 2022-03, 2022-06
支持18XX : active, crit, task_chip, 2022-10, 2023-01
支持Athena2 : active, crit, task_chip, 2022-10, 2023-01
支持1684 : active, crit, task_chip, 2022-12, 2023-02

section 框架支持
支持ONNX框架 : done, crit, task_NN, 2022-03, 2022-06
支持TFlite框架 : done, crit, task_NN, 2022-06, 2022-10
支持Caffe框架 : done, crit, task_NN, 2022-09, 2022-10
支持ONNX-MLIR : active, crit, task_NN, 2023-05, 2023-08
支持TORCH-MLIR: active, crit, task_NN, 2023-06, 2023-09
支持Tensorflow-MLIR: active, crit, task_NN, 2023-07, 2023-10

section 工具
model_runner.py: done, crit, task_tool, 2022-03, 2022-04
npz_tool.py: done, crit, task_tool, 2022-03, 2022-04
run_calibration.py: done, crit, task_tool, 2022-03, 2022-04
bmodel_dis.py: done, crit, task_tool, 2022-06, 2022-09
run_qtable.py: done, crit, task_tool, 2022-10, 2022-11
mlir2onnx.py: active, crit, task_tool, 2022-10, 2023-01

section 功能
基础layergroup: done, crit, task_func, 2022-05, 2022-06
layergroup优化1: done, crit, task_func, 2022-08, 2022-10
layergroup优化2: active, crit, task_func, 2022-10, 2023-01
cpu layer: active, crit, task_func, 2022-10, 2023-01
QAT: active, crit, task_func, 2022-09, 2023-01
动态编译: active, crit, task_func, 2022-10, 2023-03
混精度策略: done, crit, task_func, 2022-11, 2022-12
混精度策略+: active, crit, task_func, 2022-12, 2023-04
min/max策略: active, crit, task_func, 2022-12, 2023-03
支持LLVM IR: active, crit, task_func, 2022-12, 2023-03
增加TFLite算子级测试: active, crit, task_func, 2023-03, 2023-06


section 开源进程
TPU-MLIR开源: done, crit， task_os, 2022-03, 2022-05
TPU手册开源: active, crit, task_os, 2023-03, 2023-05
TPU指令代码开源: active, crit, task_os, 2023-03, 2023-05

section 模型支持
Resnet50: done, crit, task_model, 2022-03, 2022-06
Modilenet: done, crit, task_model, 2022-06, 2022-07
SSD: done, crit, task_model, 2022-06, 2022-07
Yolov5: done, crit, task_model, 2022-06, 2022-07
Vgg16: done, crit, task_model, 2022-07, 2022-08
Shufflenet: done, crit, task_model, 2022-07, 2022-08
Squeezenet: done, crit, task_model, 2022-07,2022-08
Efficientnet: done, crit, task_model, 2022-07,2022-08
Mnist: done, crit, task_model, 2022-07, 2022-08
Densenet: done, crit, task_model, 2022-08, 2022-09
Senet: done, crit, task_model, 2022-08, 2022-09
Inception: done, crit, task_model, 2022-08, 2022-09
Yolov3: done, crit, task_model, 2022-08, 2022-09
Resnet50_tflite: done, crit, task_model, 2022-06, 2022-08
Modilenet_tflite: done, crit, task_model, 2022-08, 2022-10
Inception_tflite: active, crit, task_model, 2022-09, 2022-11
Yolov5_tflite: active, crit, task_model, 2022-11, 2022-12
ssd_mobilenet: active, crit, task_model, 2022-12, 2023-01
mobilebert: active, crit, task_model, 2022-12, 2023-01
```



## 注：

| 芯片    | 产品                                                         |
| ------- | ------------------------------------------------------------ |
| BM1684X | SC7, SE7                                                     |
| BM1684  | SC5, SG6, SE6, SE5, SM5                                      |
| CV18XX  | CV1838, CV1835, CV1826, CV1825, CV1823, CV1821, CV1820, CV1813H, CV1812H, CV1811H, CV1810H, CV1812C, CV1811C |
| Athena2 | on going                                                     |


