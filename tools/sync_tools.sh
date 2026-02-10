#!/usr/bin/env bash
set -euo pipefail

# 一键完成：先统一帧率为恒定帧率，再做同步，最后可选拼接预览。
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

input_root="${PROJECT_ROOT}/data"
work_root="${PROJECT_ROOT}/data/pre_cfr_sync"
output_root="${PROJECT_ROOT}/data/output_cfr_sync"

target_fps="30"
# 默认使用屏幕红白跳变标记（更鲁棒）；需要激光/闪光时再显式指定 --marker
marker="screen"
laser_color="auto"
laser_sync_model="linear"

keep_audio=0
make_stitch=1
group_filter=""

show_help() {
  cat <<"帮助文档"
用法：
  bash tools/sync_tools.sh [选项]

选项：
  --input-root 路径            输入根目录，默认：<项目>/data
  --work-root 路径             CFR 规训输出根目录，默认：<项目>/data/pre_cfr_sync
  --output-root 路径           同步输出根目录，默认：<项目>/data/output_cfr_sync
  --fps 值                     目标帧率，只支持 30 或 29.97，默认：30
  --marker 类型                同步标记：flash / laser / screen，默认：screen
  --laser-color 颜色           激光颜色：green/red/auto，默认：auto
  --laser-sync-model 模型      激光同步模型：frame/linear/rolling，默认：linear
  --groups 列表                只处理指定组，逗号分隔，例如：1,2,3
  --keep-audio                 规训时保留音频（默认不保留）
  --skip-stitch                跳过拼接预览视频
  -h, --help                   显示帮助

示例：
  bash tools/sync_tools.sh
  bash tools/sync_tools.sh --groups 1 --fps 29.97
帮助文档
}

log() {
  printf "[%s] %s\n" "$(date "+%H:%M:%S")" "$*"
}

die() {
  echo "错误：$*" >&2
  exit 1
}

require_cmd() {
  command -v "$1" >/dev/null 2>&1 || die "未找到命令：$1"
}

force_clear_cache() {
  local cache_dir="${PROJECT_ROOT}/joblib"
  if [[ -d "$cache_dir" ]]; then
    rm -rf "$cache_dir"
    log "已强制删除缓存目录：${cache_dir}"
  else
    log "缓存目录不存在，无需删除：${cache_dir}"
  fi
}

to_ffmpeg_fps() {
  case "$1" in
    30 | 30.0 | 30.00)
      echo "30"
      ;;
    29.97 | 30000/1001)
      echo "30000/1001"
      ;;
    *)
      die "不支持的帧率：$1（仅支持 30 或 29.97）"
      ;;
  esac
}

collect_groups() {
  local -n out_ref="$1"
  out_ref=()
  while IFS= read -r name; do
    [[ -z "$name" ]] && continue
    case "$name" in
      output | output_* | pre_* | .*)
        continue
        ;;
    esac
    if compgen -G "${input_root}/${name}/*.mp4" >/dev/null; then
      out_ref+=("$name")
    fi
  done < <(find "$input_root" -mindepth 1 -maxdepth 1 -type d -printf "%f\n" | sort)
}

parse_args() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --input-root)
        [[ $# -ge 2 ]] || die "--input-root 缺少参数"
        input_root="$2"
        shift 2
        ;;
      --work-root)
        [[ $# -ge 2 ]] || die "--work-root 缺少参数"
        work_root="$2"
        shift 2
        ;;
      --output-root)
        [[ $# -ge 2 ]] || die "--output-root 缺少参数"
        output_root="$2"
        shift 2
        ;;
      --fps)
        [[ $# -ge 2 ]] || die "--fps 缺少参数"
        target_fps="$2"
        shift 2
        ;;
      --marker)
        [[ $# -ge 2 ]] || die "--marker 缺少参数"
        marker="$2"
        shift 2
        ;;
      --laser-color)
        [[ $# -ge 2 ]] || die "--laser-color 缺少参数"
        laser_color="$2"
        shift 2
        ;;
      --laser-sync-model)
        [[ $# -ge 2 ]] || die "--laser-sync-model 缺少参数"
        laser_sync_model="$2"
        shift 2
        ;;
      --groups)
        [[ $# -ge 2 ]] || die "--groups 缺少参数"
        group_filter="$2"
        shift 2
        ;;
      --keep-audio)
        keep_audio=1
        shift
        ;;
      --skip-stitch)
        make_stitch=0
        shift
        ;;
      -h | --help)
        show_help
        exit 0
        ;;
      *)
        die "未知参数：$1"
        ;;
    esac
  done
}

process_group() {
  local group="$1"
  local in_dir="${input_root}/${group}"
  local cfr_dir="${work_root}/${group}"
  local out_dir="${output_root}/${group}"

  mapfile -t input_files < <(find "$in_dir" -maxdepth 1 -type f -name "*.mp4" | sort)
  if (( ${#input_files[@]} < 2 )); then
    log "组 ${group} 的 mp4 少于 2 个，跳过。"
    return
  fi

  mkdir -p "$cfr_dir" "$out_dir"

  log "开始处理组：${group}"
  force_clear_cache

  for in_file in "${input_files[@]}"; do
    local base out_file
    base="$(basename "$in_file")"
    out_file="${cfr_dir}/${base}"

    log "规训为 CFR：${base}"
    local -a ffmpeg_cmd
    ffmpeg_cmd=(
      ffmpeg -y -hide_banner -loglevel error
      -i "$in_file"
      -r "$ffmpeg_fps"
      -vsync cfr
      -c:v libx264
      -preset veryfast
      -crf 18
      -pix_fmt yuv420p
    )

    if (( keep_audio )); then
      ffmpeg_cmd+=( -c:a aac -b:a 192k )
    else
      ffmpeg_cmd+=( -an )
    fi

    ffmpeg_cmd+=("$out_file")
    "${ffmpeg_cmd[@]}"
  done

  mapfile -t cfr_files < <(find "$cfr_dir" -maxdepth 1 -type f -name "*.mp4" | sort)
  if (( ${#cfr_files[@]} < 2 )); then
    die "组 ${group} 规训后文件不足 2 个：${cfr_dir}"
  fi

  local -a sync_cmd
  sync_cmd=(uv run synchronizevideo --marker "$marker")

  if [[ "$marker" == "laser" ]]; then
    sync_cmd+=(--laser-color "$laser_color" --laser-sync-model "$laser_sync_model")
  fi

  sync_cmd+=(--clear-cache)

  sync_cmd+=(--out-synchronized-dir "$out_dir")
  sync_cmd+=("${cfr_files[@]}")

  log "开始同步：${group}"
  "${sync_cmd[@]}"

  if (( make_stitch )); then
    if (( ${#cfr_files[@]} == 3 )); then
      log "开始拼接：${group}"
      uv run python "${PROJECT_ROOT}/tools/stitch_three_videos.py" \
        --input-dir "$out_dir" \
        --output "${out_dir}/stitched.mp4"
    else
      log "组 ${group} 不是 3 路视频，跳过拼接。"
    fi
  fi

  log "组 ${group} 完成。输出目录：${out_dir}"
}

main() {
  parse_args "$@"

  require_cmd ffmpeg
  require_cmd ffprobe
  require_cmd uv

  [[ -d "$input_root" ]] || die "输入根目录不存在：${input_root}"

  ffmpeg_fps="$(to_ffmpeg_fps "$target_fps")"

  case "$marker" in
    flash | laser | screen)
      ;;
    *)
      die "--marker 只支持 flash / laser / screen"
      ;;
  esac

  if [[ "$marker" == "laser" ]]; then
    case "$laser_color" in
      green | red | auto)
        ;;
      *)
        die "--laser-color 只支持 green/red/auto"
        ;;
    esac
    case "$laser_sync_model" in
      frame | linear | rolling)
        ;;
      *)
        die "--laser-sync-model 只支持 frame/linear/rolling"
        ;;
    esac
  fi

  local -a groups=()
  if [[ -n "$group_filter" ]]; then
    local -a raw
    IFS="," read -r -a raw <<< "$group_filter"
    for item in "${raw[@]}"; do
      local cleaned
      cleaned="$(echo "$item" | tr -d "[:space:]")"
      [[ -z "$cleaned" ]] && continue
      groups+=("$cleaned")
    done
  else
    collect_groups groups
  fi

  (( ${#groups[@]} > 0 )) || die "未找到可处理的视频目录"

  mkdir -p "$work_root" "$output_root"

  log "输入根目录：${input_root}"
  log "规训输出目录：${work_root}"
  log "同步输出目录：${output_root}"
  log "目标帧率：${ffmpeg_fps}"
  log "同步标记：${marker}"
  log "处理组：${groups[*]}"

  for group in "${groups[@]}"; do
    [[ -d "${input_root}/${group}" ]] || die "组目录不存在：${input_root}/${group}"
    process_group "$group"
  done

  log "全部处理完成。"
}

main "$@"
