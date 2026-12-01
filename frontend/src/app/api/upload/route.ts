import { NextRequest, NextResponse } from 'next/server';
import { writeFile, mkdir } from 'fs/promises';
import path from 'path';
import { videoFileError } from '@/lib/video-upload';

function resolveUploadDir(): string {
  const configured = process.env.UPLOAD_DIR?.trim();
  return configured ? path.resolve(configured) : path.join(process.cwd(), 'public', 'uploads');
}

function toResponseVideoPath(savedPath: string): string {
  const rel = path.relative(process.cwd(), savedPath);
  if (rel && !rel.startsWith('..') && !path.isAbsolute(rel)) {
    return rel.replace(/\\/g, '/');
  }
  return savedPath.replace(/\\/g, '/');
}

export async function POST(request: NextRequest) {
  try {
    let formData: FormData;
    try {
      formData = await request.formData();
    } catch {
      return NextResponse.json(
        { error: '请使用 multipart/form-data 格式上传文件' },
        { status: 400 }
      );
    }
    const file = formData.get('video') as File | null;

    if (!file) {
      return NextResponse.json(
        { error: '未找到视频文件' },
        { status: 400 }
      );
    }

    const invalidFile = videoFileError(file.name);
    if (invalidFile) {
      return NextResponse.json({ error: invalidFile }, { status: 400 });
    }

    // Validate file size (max 1GB)
    if (file.size > 1024 * 1024 * 1024) {
      return NextResponse.json(
        { error: '文件大小超过1GB限制' },
        { status: 400 }
      );
    }

    // 统一落盘至 public/uploads（支持 UPLOAD_DIR 环境变量覆盖用于测试）
    const safeName = file.name.replace(/[^\w.\-]/g, '_');
    const fileName = `upload_${Date.now()}_${safeName}`;

    const uploadDir = resolveUploadDir();
    await mkdir(uploadDir, { recursive: true });
    const savedPath = path.join(uploadDir, fileName);

    const fileBuffer = Buffer.from(await file.arrayBuffer());
    await writeFile(savedPath, fileBuffer);

    console.log('[upload] Saved:', savedPath, `(${(file.size / 1024 / 1024).toFixed(1)}MB)`);

    return NextResponse.json({
      success: true,
      videoUrl: `/uploads/${fileName}`,
      videoPath: toResponseVideoPath(savedPath),
      fileName: file.name,
      fileSize: file.size,
    });
  } catch (error) {
    console.error('[upload] Error:', error);
    const message = error instanceof Error ? error.message : '上传失败';
    return NextResponse.json(
      { error: `视频上传失败: ${message}` },
      { status: 500 }
    );
  }
}
