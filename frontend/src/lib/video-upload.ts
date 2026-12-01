// 与后端 experiment_api.py 接受的格式保持一致
export const VIDEO_EXTENSIONS: readonly string[] = ['.mp4', '.webm', '.mov', '.avi', '.mkv'];
export const VIDEO_ACCEPT = VIDEO_EXTENSIONS.join(',');
export const VIDEO_FORMATS_LABEL = 'MP4, WebM, MOV, AVI, MKV';

// 文件没拖进上传框就松手时，不让浏览器离开页面去打开文件
export function ignoreStrayFileDrag(event: DragEvent) {
  if (event.defaultPrevented || !event.dataTransfer?.types.includes('Files')) return;
  event.preventDefault();
  event.dataTransfer.dropEffect = 'none';
}

export function videoFileError(fileName: string): string | null {
  const dot = fileName.lastIndexOf('.');
  const extension = dot < 0 ? '' : fileName.slice(dot).toLowerCase();
  if (VIDEO_EXTENSIONS.includes(extension)) return null;
  return `「${fileName}」不是支持的视频文件，请选择 ${VIDEO_FORMATS_LABEL} 格式的视频`;
}
