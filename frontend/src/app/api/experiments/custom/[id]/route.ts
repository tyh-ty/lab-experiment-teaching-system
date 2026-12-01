import { NextRequest, NextResponse } from 'next/server';
import {
  attachSessionCookie,
  createBackendAuthHeaders,
  getBackendBaseUrl,
  isSameOriginMutation,
  resolveOrCreateSessionUser,
} from '../../../../../lib/server-session';

export const runtime = 'nodejs';

export async function PUT(
  request: NextRequest,
  context: { params: Promise<{ id: string }> },
) {
  if (!isSameOriginMutation(request)) {
    return NextResponse.json({ error: '禁止跨源修改' }, { status: 403 });
  }
  const { id } = await context.params;
  const { userId, isNew } = resolveOrCreateSessionUser(request);

  let payload: Record<string, unknown>;
  try {
    const raw: unknown = await request.json();
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
      return NextResponse.json({ error: '请求必须为 JSON 对象' }, { status: 400 });
    }
    payload = { ...(raw as Record<string, unknown>) };
    delete payload.userId;
  } catch {
    return NextResponse.json({ error: '请求必须为 JSON 对象' }, { status: 400 });
  }

  try {
    const upstream = await fetch(
      `${getBackendBaseUrl()}/api/experiments/custom/${encodeURIComponent(id)}`,
      {
        method: 'PUT',
        headers: {
          'Content-Type': 'application/json',
          ...createBackendAuthHeaders(userId),
        },
        body: JSON.stringify(payload),
      },
    );
    const data = await upstream.json();
    const response = NextResponse.json(data, { status: upstream.status });
    if (isNew) attachSessionCookie(response, userId);
    return response;
  } catch {
    return NextResponse.json({ error: '后端服务未连接' }, { status: 502 });
  }
}

export async function DELETE(
  request: NextRequest,
  context: { params: Promise<{ id: string }> },
) {
  if (!isSameOriginMutation(request)) {
    return NextResponse.json({ error: '禁止跨源删除' }, { status: 403 });
  }
  const { id } = await context.params;
  const { userId, isNew } = resolveOrCreateSessionUser(request);

  try {
    const upstream = await fetch(
      `${getBackendBaseUrl()}/api/experiments/custom/${encodeURIComponent(id)}`,
      {
        method: 'DELETE',
        headers: createBackendAuthHeaders(userId),
      },
    );
    const data = await upstream.json();
    const response = NextResponse.json(data, { status: upstream.status });
    if (isNew) attachSessionCookie(response, userId);
    return response;
  } catch {
    return NextResponse.json({ error: '后端服务未连接' }, { status: 502 });
  }
}
