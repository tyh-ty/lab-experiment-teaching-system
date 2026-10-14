import { NextRequest, NextResponse } from 'next/server';
import { getModelSlotDefinition } from '@/lib/model-pipeline';

interface ModelRouteContext {
  params: Promise<{ modelId: string }>;
}

export async function GET(
  _request: NextRequest,
  context: ModelRouteContext
) {
  const { modelId } = await context.params;
  const slot = getModelSlotDefinition(modelId);

  if (!slot) {
    return NextResponse.json(
      { error: '未知的模型槽位', modelId },
      { status: 404 }
    );
  }

  return NextResponse.json({
    status: 'reserved',
    slot,
    method: 'POST',
    message: '接口位置已预留，尚未连接实际模型服务。',
  });
}

export async function POST(
  _request: NextRequest,
  context: ModelRouteContext
) {
  const { modelId } = await context.params;
  const slot = getModelSlotDefinition(modelId);

  if (!slot) {
    return NextResponse.json(
      { error: '未知的模型槽位', modelId },
      { status: 404 }
    );
  }

  return NextResponse.json(
    {
      error: '模型服务尚未接入',
      code: 'MODEL_NOT_CONNECTED',
      modelId,
      stage: slot.stage,
      expectedInputs: slot.inputs,
      expectedOutputs: slot.outputs,
    },
    { status: 501 }
  );
}
