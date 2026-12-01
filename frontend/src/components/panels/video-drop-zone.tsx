'use client';

import { useState, type DragEvent as ReactDragEvent } from 'react';
import { Loader2, Upload } from 'lucide-react';
import { VIDEO_ACCEPT, VIDEO_FORMATS_LABEL } from '@/lib/video-upload';

export function VideoDropZone({ uploading, maxSizeMb, onFile, onError }: {
  uploading: boolean;
  maxSizeMb: number;
  onFile: (file: File) => void;
  onError: (message: string) => void;
}) {
  const [dragging, setDragging] = useState(false);

  function handleDragOver(event: ReactDragEvent<HTMLLabelElement>) {
    if (uploading || !event.dataTransfer.types.includes('Files')) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = 'copy';
    setDragging(true);
  }

  function handleDragLeave(event: ReactDragEvent<HTMLLabelElement>) {
    // 在框内的子元素之间移动也会触发 dragleave，真正离开才取消高亮
    if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setDragging(false);
  }

  function handleDrop(event: ReactDragEvent<HTMLLabelElement>) {
    event.preventDefault();
    setDragging(false);
    const files = Array.from(event.dataTransfer.files);
    if (uploading || files.length === 0) return;
    if (files.length > 1) {
      onError('一次只能上传一个视频，请只拖入一个文件');
      return;
    }
    onFile(files[0]);
  }

  return (
    <label
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
      className={`flex flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-12 text-center transition-colors hover:border-primary hover:bg-primary/5 cursor-pointer ${
        dragging ? 'border-primary bg-primary/5' : 'border-slate-300 bg-slate-50'
      }`}
    >
      {uploading ? (
        <>
          <Loader2 className="h-8 w-8 animate-spin text-primary" />
          <p className="mt-3 text-sm text-slate-500">正在上传视频...</p>
        </>
      ) : (
        <>
          <Upload className="h-8 w-8 text-slate-400" />
          <p className="mt-3 text-sm font-medium text-slate-700">{dragging ? '松开鼠标开始上传' : '点击或拖放上传视频'}</p>
          <p className="mt-1 text-xs text-slate-400">支持 {VIDEO_FORMATS_LABEL} | 最大 {maxSizeMb}MB</p>
        </>
      )}
      <input
        type="file"
        accept={VIDEO_ACCEPT}
        disabled={uploading}
        className="hidden"
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) onFile(file);
          // 清空后，选错再选同一个文件也能触发
          e.target.value = '';
        }}
      />
    </label>
  );
}
