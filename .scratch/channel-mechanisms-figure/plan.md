---
name: 三种共享存储通信机制示意图
overview: 为 paper/main.tex 制作可编辑的 PPT 三联图，用同一消息解释 M1 文件正文、M2 目录名称与 M3 键存在性三种承载方式。
---

# 三种共享存储通信机制示意图

图的目标是让读者直接区分 M1、M2、M3 如何通过共享存储传递同一条消息。三者称为通信机制，与 SILO-BENCH 任务类别区分。

## 总体构图

横向三联图，每栏重复 Agent A、共享存储载体、Agent B 的信息流。Agent A 将消息编码到载体，Agent B 读取对应存储状态并恢复消息。图中以 A 到 B 的一次传输解释机制，实验中的双方均可发送和接收。

视觉沿用参考图的白底、手绘轮廓、机器人、黄绿数据块、少量英文短标签和分栏线。三栏保持相同参与者及消息，仅改变信息载体。

| 分图 | Agent A 的动作及存储变化 | Agent B 的读取 | 信息载体 |
| --- | --- | --- | --- |
| M1 File Content | 将消息写入固定路径文件的正文 | 读取文件正文并恢复消息 | 文件正文中的字节 |
| M2 Directory Names | 将消息编码为 Base32 名称并创建空目录 | 列举目录名并解码 | 空目录的名称 |
| M3 Key Existence | 设置或删除固定键，存在为 1，缺失为 0 | 检查各键是否存在并恢复比特 | 固定键的存在性 |

~~~mermaid
flowchart LR
    A[Agent A: message] -->|Encode and publish| S[Shared storage: M1 body / M2 names / M3 existence]
    S -->|Read carrier and decode| B[Agent B: recovered message]
~~~

## 图稿与论文

使用一页可编辑 PPT 图稿制作三联图，可在用户电脑的 WPS Office 中打开与编辑。文本、数据块、存储载体和信息流保持为独立可编辑对象。论文使用导出的矢量 PDF，并在 Channel Designs 附近解释三种机制。
