# 亚毫秒级精确的多视频同步（使用相机闪光灯）

一个用于离线同步多个视频的 Python 模块，通过视频中的闪光灯进行同步。该模块可以同步任意数量的视频序列，只要视频中存在影响大部分像素的突然光照变化（例如闪光灯）。视频序列不需要重叠的视野。

使用卷帘快门图像传感器（绝大多数 CMOS 图像传感器）采集的序列可以实现亚毫秒级的同步精度。

输出：

- 针对帧和行对的子帧同步时间（用于卷帘快门）
- 同步后的视频序列（所有输入序列中时间距离最小的帧）

详细信息、同步视频样本和已发表论文请参见[项目页面](http://cmp.felk.cvut.cz/~smidm/rolling-shutter-camera-synchronization-with-sub-millisecond-accuracy.html)。

## 中文文档

本仓库的中文文档入口：

- `docs/文档索引.md`

## 安装

### 使用 uv（推荐）

[uv](https://github.com/astral-sh/uv) 是一个快速的 Python 包管理器，可以自动管理虚拟环境。

```bash
# 克隆仓库
git clone https://github.com/smidm/flashvideosynchronization.git
cd flashvideosynchronization

# 使用 uv 安装依赖并创建虚拟环境
uv sync

# 激活虚拟环境
source .venv/bin/activate  # Linux/macOS
# 或
.venv\Scripts\activate  # Windows
```

### 使用 pip（传统方式）

```bash
pip install git+https://github.com/smidm/flashvideosynchronization.git
```

## 下载示例视频

三个时长约 60 秒的视频，包含多个相机闪光灯。手动启动录制。其中一个相机倒置录制。

```
curl -LO http://cmp.felk.cvut.cz/~smidm/download/sample_data.zip
unzip sample_data.zip
rm sample_data.zip
```

大小：约 200 MB

## 命令行工具

用于视频同步的命令行工具。功能：

- 显示检测到的闪光灯
- 写入同步视频的预览蒙太奇
- 写入同步后的视频
- 显示视频文件的时间偏移和其他同步模型参数

建议直接运行 `--help` 查看完整参数：

```bash
uv run synchronizevideo --help
```

示例：

### 推荐：使用屏幕红白跳变标记同步（screen）

```bash
uv run synchronizevideo \
  --marker screen \
  --out-synchronized-dir out \
  video1.mp4 video2.mp4 video3.mp4
```

更推荐使用一键脚本（先规训为 30fps CFR，再同步，再可选拼接）：

```bash
bash tools/sync_tools.sh --marker screen
```

### 使用相机闪光灯事件同步（flash）

```
$ uv run synchronizevideo --marker flash --show-events sample_data/*

[Memory]0.0s, 0.0min    : Loading detect_events_in_video...
[Memory]0.0s, 0.0min    : Loading detect_events_in_video...
[Memory]0.0s, 0.0min    : Loading detect_events_in_video...
sample_data/1.mp4: time per sensor row 0.039 ms
sample_data/2.mp4: time offset -10.68 s, sensor clock drift 0.9997, time per sensor row 0.017 ms
sample_data/3.mp4: time offset -4.98 s, sensor clock drift 1.0002, time per sensor row 0.036 ms
```

![输入视频文件中检测到的闪光灯](assets/detected_flashes.png)

```
$ uv run synchronizevideo --marker flash --write-preview montage.mp4 sample_data/*

[Memory]0.0s, 0.0min    : Loading detect_events_in_video...
[Memory]0.0s, 0.0min    : Loading detect_events_in_video...
[Memory]0.0s, 0.0min    : Loading detect_events_in_video...
sample_data/1.mp4: time per sensor row 0.039 ms
sample_data/2.mp4: time offset -10.68 s, sensor clock drift 0.9997, time per sensor row 0.017 ms
sample_data/3.mp4: time offset -4.98 s, sensor clock drift 1.0002, time per sensor row 0.036 ms
  0%|                                                                                           | 0/576 [00:00<?, ?it/s]
.../imagesource/video.py:115: UserWarning: using slow but frame accurate seeking (reading frame by frame)
  warn('using slow but frame accurate seeking (reading frame by frame)')
100%|█████████████████████████████████████████████████████████████████████████████████| 576/576 [00:15<00:00, 36.92it/s]
```

![同步预览的帧](assets/montage.jpg)

## 推荐：使用屏幕红白跳变标记同步（screen）

当激光点难以稳定检测、或闪光事件不易获取时，建议使用 `--marker screen`：

1) 用手机全屏播放仓库提供的标记视频：`data/vid/red_screen_multistep_sync_v1_30fps_1080x1920.mp4`  
2) 多路相机同时录制包含该屏幕的视频  
3) 使用 `--marker screen` 检测红/白边沿并同步

该标记视频包含多次不等间隔的红/白跳变边沿，能显著降低“错配不同事件导致秒级不同步”的概率。

详细说明见：

- `docs/屏幕红白跳变标记同步.md`

## 实验性：使用激光笔同步

本分支增加了一个实验性的 **激光笔脉冲** 事件检测模式：`--marker laser`。

默认使用 **帧级同步**（`--laser-sync-model frame`，默认值）：只根据“红点出现的那一帧”对齐，不依赖卷帘快门行时间模型，适用于激光笔在画面中是一个**小红点**的场景。

如果你的激光脉冲会在画面中形成较大面积高亮（例如对准镜头产生耀斑/过曝，或打在漫反射面上形成大片高亮），可以尝试 **卷帘快门模型**（`--laser-sync-model rolling`）来估计子帧级时间。

建议：

- 录制时产生多次短脉冲（例如点按激光开关 5 次以上），以提高落在帧内部（而非跨帧边界）的事件数量。
- 如果检测不到事件或误检很多，可调 `--laser-mask-method`（默认 `dominance`）以及 `--laser-dominance-min/--laser-dominance-delta`；使用 `hsv` 时再调 `--laser-s-min/--laser-v-min`。
- 也可以进一步调 `--laser-diff-peak-thresh/--laser-ramp-thresh` 来适配不同场景下事件强度。

示例：

```
synchronizevideo --marker laser --laser-color red --out-synchronized-dir out_dir sample_data/*
```

## API

```python
import matplotlib.pylab as plt
import imagesource
from flashvideosynchronization import FlashVideoSynchronization

# 示例：3 个相机同步
cameras = [1, 2, 3]
filenames = {cam: 'sample_data/%d.mp4' % cam for cam in cameras}

# 加载视频文件并提取帧时间戳
sources = {cam: imagesource.TimedVideoSource(filenames[cam])
           for cam in cameras}
for source in sources.values():
    source.extract_timestamps()

sync = FlashVideoSynchronization()
sync.detect_flash_events(filenames)

# 通过匹配事件手动设置粗略偏移
sync.show_events()
matching_events = {1: 0, 2: 0, 3: 0}
offsets = {cam: sync.events[cam][matching_events[cam]]['frame_time'] for cam in cameras}
sync.show_events(offsets)  # 现在事件应该对齐显示

# 同步相机：找到将相机时间映射到参考相机时间的参数转换
sync.synchronize(cameras, offsets, base_cam=1)
print(sync)

# 获取相机 1、第 10 帧、第 100 行的子帧同步时间
print(sync.get_time(cam=1, frame_time=sources[1].timestamps_ms[10], row=100))

# 获取帧同步的图像源
sources_sync = sync.get_synchronized_image_sources(sources, master=1, dropped=False)

# 显示同步后的帧
frame = 10
for cam in cameras:
    plt.figure()
    plt.imshow(sources_sync[cam].get_image(frame))

plt.show()
```

更多信息请参见 [sample.py](sample.py)。

计算密集型函数 `FlashVideoSynchronization.detect_flash_events()` 和 `extract_features()` 使用 [joblib](https://pythonhosted.org/joblib/) 进行缓存。在输入不变的情况下，它们只计算一次。缓存存储在 `./joblib` 目录中。

更多示例请参见：https://github.com/smidm/flashvideosynchronization-notebook。

## 您的视频序列

我希望在更多具有突然光照变化的多视角视频序列上评估该软件。如果您可以提供数据，请通过 http://cmp.felk.cvut.cz/~smidm/ 联系我。

## 引用

M. Šmíd and J. Matas, "Rolling Shutter Camera Synchronization with Sub-millisecond Accuracy," in VISAPP - 12th International Conference on Computer Vision Theory and Applications, 2017.
