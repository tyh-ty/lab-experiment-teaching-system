import { NextRequest, NextResponse } from 'next/server';
import { writeFile, mkdir } from 'fs/promises';
import path from 'path';

// 视频保存到 public/uploads：前端可 HTTP 预览，后端（同机）按绝对路径读取
const UPLOAD_DIR = path.join(process.cwd(), 'public', 'uploads');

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

    // Validate file size (max 1GB)
    if (file.size > 1024 * 1024 * 1024) {
      return NextResponse.json(
        { error: '文件大小超过1GB限制' },
        { status: 400 }
      );
    }

    const safeName = file.name.replace(/[^\w.\-]/g, '_');
    const fileName = `upload_${Date.now()}_${safeName}`;

    await mkdir(UPLOAD_DIR, { recursive: true });
    const publicPath = path.join(UPLOAD_DIR, fileName);

    const fileBuffer = Buffer.from(await file.arrayBuffer());
    await writeFile(publicPath, fileBuffer);

    console.log('[upload] Saved:', publicPath, `(${(file.size/1024/1024).toFixed(1)}MB)`);

    return NextResponse.json({
      success: true,
      videoUrl: `/api/videos/${fileName}`,
      videoPath: publicPath.replace(/\\/g, '/'),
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
