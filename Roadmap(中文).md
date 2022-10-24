本文介绍[TPU-MLIR](https://github.com/sophgo/tpu-mlir)的开发方向，包括主要目标、计划等等

## 主要 目标

- 保持定期同步最新的[llvm-project](https://github.com/llvm/llvm-project)
- 持续维护高质量、易测试和文档化的功能模块
- 持续支持各种各样的神经网络模型，比如yolo、ssd、bert等等
- 支持各种各样的芯片类型，特别是算能的TPU芯片，比如BM1684x、BM1684、CV183x等等
- 保证充分发挥芯片的性能，以及高精度，特别是INT8量化模型
- 支持各种有利于开发的便捷工具，方便调试或提升开发效率

## Plans

``` mermaid
gantt
dateformat YYYY-MM
title  计划【2022-2023】

section 芯片支持
支持1684x : done, crit, task_chip, 2022-03, 2022-06
支持1684 : active, crit, task_chip, 2022-10, 2022-12
支持18xx : active, crit, task_chip, 2022-10, 2022-12
支持Athena2 : active, crit, task_chip, 2022-11, 2022-12

section 框架支持
支持ONNX框架 : done, crit, task_NN, 2022-03, 2022-06
支持TFlite框架 : done, crit, task_NN, 2022-06, 2022-10
支持Caffe框架 : done, crit, task_NN, 2022-09, 2022-10

section 工具
model_runner.py: done, crit, task_tool, 2022-03, 2022-04
npz_tool.py: done, crit, task_tool, 2022-03, 2022-04
run_calibration.py: done, crit, task_tool, 2022-03, 2022-04
bmodel_dis.py: done, crit, task_tool, 2022-06, 2022-09
mlir2onnx.py: active, crit, task_tool, 2022-10, 2023-01

section 功能
基础layergroup: done, crit, task_func, 2022-05, 2022-06
layergroup优化1: done, crit, task_func, 2022-08, 2022-10
layergroup优化2: active, crit, task_func, 2022-10, 2023-01
cpu layer: active, crit, task_func, 2022-10, 2023-01
动态编译: active, crit, task_func, 2022-10, 2023-03
混精度: active, crit, task_func, 2022-11, 2023-03
min/max策略: active, crit, task_func, 2022-12, 2023-03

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


