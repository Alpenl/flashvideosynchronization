import imagesource
from flashvideosynchronization import FlashVideoSynchronization
import matplotlib.pylab as plt

# 三路相机同步示例
cameras = [1, 2, 3]
filenames = {cam: "sample_data/%d.mp4" % cam for cam in cameras}

# 加载视频并提取每帧时间戳
sources = {cam: imagesource.TimedVideoSource(filenames[cam]) for cam in cameras}
for source in sources.values():
    source.extract_timestamps()

# 检测闪光事件
sync = FlashVideoSynchronization()
sync.detect_flash_events(filenames)

# # 保存所有检测到的事件（用于分析）
# features = {cam: extract_features(filenames[cam], compute_luminance_median, dtype=np.uint8) for cam in cameras}
# sync.save_event_images(sources, features, 'out/events')

# 手动通过匹配一个事件来设置粗略 offset
sync.show_events()
matching_events = {1: 0, 2: 0, 3: 0}
offsets = {cam: sync.events[cam][matching_events[cam]]["frame_time"] for cam in cameras}
sync.show_events(offsets)  # 此时事件应当已经对齐

# 拟合同步模型：寻找将相机时间映射到参考相机时间的参数
sync.synchronize(cameras, offsets, base_cam=1)
print(sync.model)

print(sync.get_time(1, 0, 1000))

# 获取按帧对齐后的同步视频源
sources_sync = sync.get_synchronized_image_sources(
    sources, master=1, dropped=False
)  # , perfect_master=False)

# 使用同步后的视频源展示对齐帧，并显示时间偏差
frame = 0
for i, (cam, source) in enumerate(sources_sync.items()):
    plt.figure()
    plt.title("err: %02.f ms" % source.get_synchronization_error(frame))
    img = source.get_image(frame)
    if img is not None:
        plt.imshow(img)
    plt.grid(False)
    plt.axis("off")
plt.show()
