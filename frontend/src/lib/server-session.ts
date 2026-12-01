import { createHmac, randomBytes, timingSafeEqual } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import type { NextRequest, NextResponse } from 'next/server';

const SESSION_COOKIE_NAME = 'lab_session';

export function getBackendBaseUrl(): string {
  return (process.env.BACKEND_URL || 'http://localhost:5001').replace(/\/+$/, '');
}

function getLocalSecretPath(): string {
  // Share auto-generated local dev secret with backend/output/.internal-auth-secret.
  return resolve(process.cwd(), '..', 'backend', 'output', '.internal-auth-secret');
}

function getAuthSecret(): string {
  const configured = (process.env.LAB_INTERNAL_AUTH_SECRET || '').trim();
  if (configured) return configured;
  if (process.env.NODE_ENV === 'production') {
    throw new Error('LAB_INTERNAL_AUTH_SECRET must be set in production');
  }
  const secretPath = getLocalSecretPath();
  if (existsSync(secretPath)) {
    const existing = readFileSync(secretPath, 'utf8').trim();
    if (existing) return existing;
  }
  mkdirSync(dirname(secretPath), { recursive: true });
  const generated = randomBytes(32).toString('hex');
  writeFileSync(secretPath, `${generated}\n`, 'utf8');
  return generated;
}

function hmacHex(payload: string): string {
  return createHmac('sha256', getAuthSecret()).update(payload, 'utf8').digest('hex');
}

function signCookieValue(userId: string): string {
  return `${userId}.${hmacHex(`cookie:${userId}`)}`;
}

function verifyCookieValue(raw: string | undefined): string | null {
  if (!raw) return null;
  const dot = raw.lastIndexOf('.');
  if (dot <= 0 || dot >= raw.length - 1) return null;
  const userId = raw.slice(0, dot).trim();
  const sig = raw.slice(dot + 1).trim();
  if (!userId || userId.length > 64) return null;
  const expected = hmacHex(`cookie:${userId}`);
  const a = Buffer.from(sig, 'utf8');
  const b = Buffer.from(expected, 'utf8');
  if (a.length !== b.length || !timingSafeEqual(a, b)) return null;
  return userId;
}

export function resolveOrCreateSessionUser(request: NextRequest): {
  userId: string;
  isNew: boolean;
} {
  const existing = verifyCookieValue(request.cookies.get(SESSION_COOKIE_NAME)?.value);
  if (existing) {
    return { userId: existing, isNew: false };
  }
  const fresh = `u_${randomBytes(12).toString('hex')}`;
  return { userId: fresh, isNew: true };
}

export function attachSessionCookie(response: NextResponse, userId: string): void {
  response.cookies.set(SESSION_COOKIE_NAME, signCookieValue(userId), {
    httpOnly: true,
    sameSite: 'lax',
    secure: process.env.NODE_ENV === 'production',
    path: '/',
    maxAge: 60 * 60 * 24 * 365,
  });
}

export function createBackendAuthHeaders(userId: string, nowMs: number = Date.now()): Record<string, string> {
  const ts = String(Math.floor(nowMs / 1000));
  const sig = hmacHex(`${userId}:${ts}`);
  return {
    'X-Lab-User-Id': userId,
    'X-Lab-Auth-Ts': ts,
    'X-Lab-Auth-Sig': sig,
  };
}

export function isSameOriginMutation(request: NextRequest): boolean {
  const origin = request.headers.get('origin');
  if (!origin) return false;
  try {
    const originUrl = new URL(origin);
    const forwardedProto = request.headers.get('x-forwarded-proto')?.split(',')[0]?.trim();
    const expectedProto = forwardedProto
      ? `${forwardedProto.replace(/:$/, '')}:`
      : request.nextUrl.protocol || 'http:';
    const expectedHost = request.headers.get('host') || request.nextUrl.host;
    if (!expectedHost) return false;
    return originUrl.protocol === expectedProto && originUrl.host === expectedHost;
  } catch {
    return false;
  }
}
