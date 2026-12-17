# SUGA · 场景图引导的空间可控图像生成

[项目首页](../README.md) · [接口说明](method.md) · [原始样图与提示词](gallery.md)

## 提示词要求翠鸟朝右，画出来却朝左

![原版 Janus-Pro-7B 的六张翠鸟样图，左组要求朝左，右组要求朝右](../assets/kingfisher.png)

[两组提示词](gallery.md)分别要求翠鸟站在右侧树枝上朝左、站在左侧树枝上朝右。**六张图里的鸟喙都朝左。**

框能指定翠鸟站在哪里，朝向还需要单独表达。SUGA 把物体的位置和有方向的关系分开，让用户既能移动物体，也能指定它看向谁。

## 先改注视对象，再移动它

![从初稿或参考图出发，通过指令和拖框修改同一张场景图](../assets/workflow.png)

从参考图或初稿出发，用户可以用一句话切换注视对象，再拖动目标框调整位置。确认布局后，原始提示词和目标图共同引导生成。生成的新图可以作为下一轮的参考图。

## 共享主干与可编辑场景图

![理解、多轮编辑与生成](../assets/gaze-architecture.png)

按设计，理解和生成共用同一个 Transformer。当前原型分别构建送入主干的两组特征。样图库展示原版 Janus-Pro 的输出。

| 环节 | 代码和示例 |
|---|---|
| 图像理解 | [SGMA](../suga/sgma.py) 将 CLIP 或 SigLIP 图像块与已有实例框连接，沿有向关系聚合，拼接视觉、场景和文本特征。 |
| 条件生成 | [SG-MCP](../suga/prompter.py) 的 `encode_target` 分别编码三个实例和一条有向三元组，结合原始提示词，输出给主干使用的条件向量。 |

## 试试两轮编辑

在[编辑器文件页](../examples/editor.html)下载原始 HTML，用浏览器打开。示例用预设实例和中文快捷指令更新插画。

1. 点击“修改关系”，对比[初始状态](../examples/gaze/initial.json)和[第一轮](../examples/gaze/redirect.json)。猫的注视对象从 B1 变成 B2，三个框保持原位。
2. 把 B2 拖到猫的上方，点击“导出场景图”。[第二轮](../examples/gaze/move.json)只改变 B2 的坐标，注视关系保持不变。

在仓库根目录运行[接口测试](../tests/test_target.py)检查这两次修改对应的特征变化。

~~~bash
python -m pip install torch numpy scipy
python -m unittest discover -s tests -p test_target.py -v
~~~

[模型接口](method.md) · [原版 Janus 提示词对照](gallery.md) · [GQA 基线](baseline.json)
